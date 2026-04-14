import os
import inspect
from typing import Dict, Tuple, List, Any
import torch
import torch.nn as nn
import wandb
from tqdm import tqdm
from hw4lib.decoding import SequenceGenerator
from .base_trainer import BaseTrainer

class LMTrainer(BaseTrainer):
    def __init__(self, model, tokenizer, config, run_name, config_file, device, model_summary_str=None):
        # Provide a fallback summary string if none is given
        if model_summary_str is None:
            model_summary_str = repr(model)
        self.model_summary = model_summary_str
        super().__init__(model, tokenizer, config, run_name, config_file, device)
        self.best_perplexity = float('inf')

        def score_fn(x):
            logits, _ = model(x, target_lengths=None)
            return logits[:, -1, :]

        max_len = (
            config['model'].get('max_len')
            or getattr(model, 'max_len', None)
            or getattr(model, 'max_length', None)
            or 1024
        )

        self.sequence_generator = SequenceGenerator(
            score_fn=score_fn,
            tokenizer=tokenizer,
            max_length=max_len,
            device=device
        )
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=config['loss']['label_smoothing'],
            ignore_index=tokenizer.pad_id
        )

    def _train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        total_tokens = 0
        pbar = tqdm(dataloader, desc=f"Epoch {self.current_epoch + 1} Train", leave=False)
        for batch_idx, batch in enumerate(pbar):
            shifted, golden, lengths = batch
            shifted = shifted.to(self.device)
            golden = golden.to(self.device)
            lengths = lengths.to(self.device)
            self.optimizer.zero_grad()
            outputs, _ = self.model(shifted, lengths)
            loss = self.criterion(outputs.view(-1, outputs.size(-1)), golden.view(-1))
            loss.backward()
            if (batch_idx + 1) % self.config['training']['gradient_accumulation_steps'] == 0:
                if self.config['training'].get('clip_grad_norm', False):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['training']['clip_grad_norm'])
                self.optimizer.step()
                self.scheduler.step()
            total_loss += loss.item() * golden.numel()
            total_tokens += golden.numel()
            ppl = torch.exp(loss).item()
            pbar.set_postfix({'loss': loss.item(), 'ppl': ppl, 'lr': self.scheduler.get_last_lr()[0]})
            if self.config['training']['use_wandb']:
                wandb.log({"train/loss": loss.item(), "train/ppl": ppl, "train/lr": self.scheduler.get_last_lr()[0]})
        avg_loss = total_loss / total_tokens
        avg_ppl = torch.exp(torch.tensor(avg_loss)).item()
        return {"loss": avg_loss, "perplexity": avg_ppl}, {}

    def _validate_epoch(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        pbar = tqdm(dataloader, desc=f"Epoch {self.current_epoch + 1} Val", leave=False)
        with torch.no_grad():
            for batch in pbar:
                shifted, golden, lengths = batch
                shifted = shifted.to(self.device)
                golden = golden.to(self.device)
                lengths = lengths.to(self.device)
                outputs, _ = self.model(shifted, lengths)
                loss = self.criterion(outputs.view(-1, outputs.size(-1)), golden.view(-1))
                total_loss += loss.item() * golden.numel()
                total_tokens += golden.numel()
                ppl = torch.exp(loss).item()
                pbar.set_postfix({'loss': loss.item(), 'ppl': ppl})
        avg_loss = total_loss / total_tokens
        avg_ppl = torch.exp(torch.tensor(avg_loss)).item()
        if self.config['training']['use_wandb']:
            wandb.log({"val/loss": avg_loss, "val/ppl": avg_ppl})
        return {"loss": avg_loss, "perplexity": avg_ppl}, {}

    def generate(self, model, seed_text, max_seq_len=100, num_return_sequences=1):
        self.model.eval()
        input_ids = torch.tensor(self.tokenizer.encode(seed_text)).unsqueeze(0).to(self.device)
        generated = []
        with torch.no_grad():
            for _ in range(num_return_sequences):
                curr = input_ids.clone()
                for _ in range(max_seq_len - curr.size(1)):
                    logits = self.sequence_generator.score_fn(curr)
                    next_token = logits.argmax(dim=-1, keepdim=True)
                    curr = torch.cat([curr, next_token], dim=1)
                    if next_token.item() == self.tokenizer.eos_id:
                        break
                generated.append(self.tokenizer.decode(curr.squeeze(0).tolist()))
        return generated

    def train(self, train_loader, val_loader, epochs):
        self.model.to(self.device)
        start_epoch = self.current_epoch
        for epoch in range(start_epoch, epochs):
            self.current_epoch = epoch
            train_metrics, _ = self._train_epoch(train_loader)
            val_metrics, _ = self._validate_epoch(val_loader)
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_metrics['loss']:.4f} | Train PPL: {train_metrics['perplexity']:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val PPL: {val_metrics['perplexity']:.4f}")
            is_best = val_metrics['perplexity'] < self.best_perplexity
            if is_best:
                self.best_perplexity = val_metrics['perplexity']
                self.save_checkpoint('checkpoint-best-metric-model.pth')
            self.save_checkpoint('checkpoint-last-epoch-model.pth')
            if self.config['training']['use_wandb']:
                wandb.log({"epoch": epoch, "val/best_ppl": self.best_perplexity})
        print("Training finished.")

    def evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        generated_texts = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
                shifted, golden, lengths = batch
                shifted = shifted.to(self.device)
                golden = golden.to(self.device)
                lengths = lengths.to(self.device)
                outputs, _ = self.model(shifted, lengths)
                loss = self.criterion(outputs.view(-1, outputs.size(-1)), golden.view(-1))
                total_loss += loss.item() * golden.numel()
                total_tokens += golden.numel()
                if len(generated_texts) < 10:
                    for i in range(min(3, shifted.size(0))):
                        prompt = shifted[i:i+1]
                        gen_ids, _ = self.sequence_generator.generate_greedy(prompt, temperature=1.0, repeat_penalty=1.0)
                        gen_text = self.tokenizer.decode(gen_ids[0].tolist())
                        generated_texts.append(gen_text)
        avg_loss = total_loss / total_tokens
        avg_ppl = torch.exp(torch.tensor(avg_loss)).item()
        metrics = {"loss": avg_loss, "perplexity": avg_ppl}
        generation_results = {"greedy": generated_texts}
        if self.config['training']['use_wandb']:
            wandb.log({"eval/loss": avg_loss, "eval/perplexity": avg_ppl})
        print(f"Evaluation complete. Loss: {avg_loss:.4f}, Perplexity: {avg_ppl:.4f}")
        return metrics, generation_results

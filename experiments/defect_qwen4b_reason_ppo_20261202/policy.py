"""Sample and replay the exact two-stage language policy used by PPO."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import GenerationConfig, LogitsProcessor, StoppingCriteria, StopStringCriteria


def selected_logp(logits, ids):
    scores = logits.float()
    return scores.gather(-1, ids.unsqueeze(-1)).squeeze(-1) - scores.logsumexp(-1)


class SampleLogProbs(LogitsProcessor):
    """Read the sampled token at the next step without saving all vocabulary scores."""

    def __init__(self):
        self.previous = None
        self.points = []

    def __call__(self, input_ids, scores):
        if self.previous is not None:
            self.points.append(selected_logp(self.previous, input_ids[:, -1]))
        self.previous = scores
        return scores

    def finish(self, output):
        self.points.append(selected_logp(self.previous, output[:, -1]))
        return torch.stack(self.points, dim=1).tolist()


class ReasonBoundary(StoppingCriteria):
    def __init__(self, stop, prompts, eos):
        self.stop = stop
        self.prefix_width = prompts.shape[1]
        self.lengths = torch.zeros_like(prompts[:, 0])
        self.ended_with_marker = self.lengths.bool()
        self.eos = prompts.new_tensor(eos)

    def __call__(self, input_ids, scores, **kwargs):
        marker = self.stop(input_ids, scores, **kwargs)
        eos = torch.isin(input_ids[:, -1], self.eos)
        first = (self.lengths == 0) & (marker | eos)
        self.lengths = self.lengths.masked_fill(first, input_ids.shape[1] - self.prefix_width)
        self.ended_with_marker |= first & marker
        return marker


class Policy:
    def __init__(self, model, tokenizer, tokens, reason_limit):
        self.model, self.tokenizer = model, tokenizer
        self.labels = tuple(tokens)
        self.action_ids = tuple(tokens.values())
        self.reason_limit = reason_limit
        self.reason_prefix = self.encode("Reason:")
        self.action_prefix = self.encode("Action:")
        self.separator = self.encode("\nAction:")
        self.stop = StopStringCriteria(tokenizer, "\nAction:")
        eos = model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else eos
        self.critic = nn.Linear(model.config.hidden_size, 1, device="cuda")
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.reference = {name.removeprefix("model."): p.detach().clone()
                          for name, p in model.named_parameters() if p.requires_grad}
        if any(name not in dict(model.model.named_parameters()) for name in self.reference):
            raise ValueError("Unexpected placement of the reference LoRA weights")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def pack(self, sequences, *, left=False):
        width = max(map(len, sequences))
        ids = torch.full((len(sequences), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, sequence in enumerate(sequences):
            start = width - len(sequence) if left else 0
            ids[i, start:start + len(sequence)] = torch.tensor(sequence)
            mask[i, start:start + len(sequence)] = 1
        return {"input_ids": ids.cuda(), "attention_mask": mask.cuda()}

    def action_logp(self, hidden, legal):
        weight = self.model.get_output_embeddings().weight
        allowed = weight.index_select(0, torch.tensor(self.action_ids[:legal], device=weight.device))
        return F.linear(hidden, allowed).float().log_softmax(-1)

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def macro(self, contexts, counts):
        batch = self.pack([ids + self.action_prefix for ids in contexts], left=True)
        hidden = torch.func.functional_call(self.model.model, self.reference, (),
                                            {**batch, "use_cache": False}).last_hidden_state[:, -1]
        return [int(self.action_logp(h, count).argmax()) for h, count in zip(hidden, counts, strict=True)]

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def reason(self, contexts, counts, *, sample):
        prompts = [ids + self.reason_prefix for ids in contexts]
        padded = self.pack(prompts, left=True)
        boundary = ReasonBoundary(self.stop, padded["input_ids"], self.eos)
        collector = SampleLogProbs()
        generation = GenerationConfig(
            max_new_tokens=self.reason_limit, do_sample=sample, temperature=1.0, top_p=1.0, top_k=0,
            use_cache=True, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.eos,
        )
        completed = self.model.generate(**padded, generation_config=generation,
                                        stopping_criteria=[boundary], logits_processor=[collector] if sample else [])
        offset = padded["input_ids"].shape[1]
        generated = completed[:, offset:].tolist()
        logs = collector.finish(completed) if sample else [[] for _ in prompts]
        rows = []
        for prompt, tokens, length, marker, logp, count in zip(
            prompts, generated, boundary.lengths.tolist(), boundary.ended_with_marker.tolist(),
            logs, counts, strict=True,
        ):
            fresh = tokens[:length or len(tokens)]
            if marker:
                tail = fresh
            else:
                body = fresh[:-1] if fresh[-1] in self.eos else fresh
                tail = body + self.separator
            rows.append({"ids": prompt + tail, "reason_ids": fresh, "start": len(prompt),
                         "legal": count, "old_reason": logp[:len(fresh)], "capped": length == 0})
        hidden = self.model.model(**self.pack([r["ids"] for r in rows]), use_cache=False).last_hidden_state
        for row, h in zip(rows, hidden, strict=True):
            logp = self.action_logp(h[len(row["ids"]) - 1], row["legal"])
            action = int(torch.multinomial(logp.exp(), 1)) if sample else int(logp.argmax())
            with torch.autocast("cuda", enabled=False):
                value = self.critic(h[row["start"] - 1].float()).squeeze()
            row.update(action=action, old_action=float(logp[action]), value=float(value))
        return rows

    def forward(self, rows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.model.model(**self.pack([r["ids"] for r in rows]),
                                      use_cache=False).last_hidden_state
            scores = []
            for row, h in zip(rows, hidden, strict=True):
                start = row["start"] - 1
                targets = h.new_tensor(row["reason_ids"], dtype=torch.long)
                leaves = h[start:start + targets.numel()]
                head = self.model.get_output_embeddings()

                def log_probs(features, ids):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return selected_logp(head(features), ids)

                # Recompute vocabulary projections on backward to keep memory bounded.
                reason = torch.cat([checkpoint(log_probs, chunk, labels, use_reentrant=False)
                                    for chunk, labels in zip(leaves.split(32), targets.split(32), strict=True)])
                action = self.action_logp(h[len(row["ids"]) - 1], row["legal"])[row["action"]]
                scores.append((reason, action, h[start].detach()))
        return [(reason, action, self.critic(features.float()).squeeze()) for reason, action, features in scores]

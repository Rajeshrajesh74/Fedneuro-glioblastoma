"""FedProx with reliability-weighted aggregation (simulated in a single process; one loader per client)."""
import copy
import torch


def local_update(model, loss_fn, loader, cfg, gparams):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    tot, nb = 0.0, 0
    for _ in range(cfg.local_epochs):
        for batch in loader:
            loss = loss_fn(model, batch)
            prox = sum(((p - gparams[n]) ** 2).sum() for n, p in model.named_parameters())
            loss = loss + 0.5 * cfg.mu * prox                 # FedProx proximal term
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, tot / max(nb, 1)


def aggregate(states, weights):
    w = torch.tensor(weights, dtype=torch.float32); w = w / w.sum()
    out = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            out[k] = sum(wi * s[k] for wi, s in zip(w, states))
        else:
            out[k] = states[0][k]
    return out


def fedprox(global_model, loaders, loss_fn, cfg, reliab=None, tag="", rounds=None):
    dev = cfg.device
    global_model.to(dev)
    for r in range(rounds or cfg.rounds):
        gp = {n: p.detach().clone() for n, p in global_model.named_parameters()}
        states, weights, losses = [], [], []
        for name, loader in loaders.items():
            local = copy.deepcopy(global_model)
            st, l = local_update(local, loss_fn, loader, cfg, gp)
            states.append(st); losses.append(l)
            weights.append(len(loader.dataset) * (reliab.get(name, 1.0) if reliab else 1.0))
        global_model.load_state_dict(aggregate(states, weights))
        print(f"[{tag}] round {r + 1}/{rounds or cfg.rounds}  client losses: "
              + ", ".join(f"{n}={l:.3f}" for n, l in zip(loaders, losses)))
    return global_model

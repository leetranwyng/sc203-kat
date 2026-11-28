"""Exact entropy-of-mean gradient, evaluated one candidate/view at a time."""
import torch


def entropy(probability):
    return -(probability * probability.clamp_min(torch.finfo(probability.dtype).tiny).log()).sum()


def entropy_logprob_coefficients(p0, p1, object_count):
    """d(mean_object H((p0+p1)/2))/d each view's unnormalized log scores."""
    mean = (p0 + p1) / 2
    a = -(mean.clamp_min(torch.finfo(mean.dtype).tiny).log() + 1) / (2 * object_count)
    return tuple((p * (a - (a * p).sum())).detach() for p in (p0, p1))


def equivalence_fixture():
    """Compare joint autograd to recomputation, including the single AdamW step."""
    torch.manual_seed(17)
    x = torch.randn(4, 7, dtype=torch.float64)
    ws = [torch.randn(2, 3, 28, dtype=torch.float64), torch.randn(2, 5, 28, dtype=torch.float64)]
    full = x.clone().requires_grad_()
    opt = torch.optim.AdamW([full], lr=1e-3, weight_decay=0)
    losses = [entropy(torch.softmax(w @ full.flatten(), -1).mean(0)) for w in ws]
    loss = torch.stack(losses).mean()
    loss.backward()
    g = full.grad.clone()
    opt.step()
    streamed = x.clone().requires_grad_()
    opt2 = torch.optim.AdamW([streamed], lr=1e-3, weight_decay=0)
    for w in ws:
        with torch.no_grad():
            p = torch.softmax(w @ streamed.flatten(), -1)
            coefficients = entropy_logprob_coefficients(p[0], p[1], len(ws))
        for view in range(2):
            for index in range(w.shape[1]):
                score = w[view, index] @ streamed.flatten()
                (score * coefficients[view][index]).backward()
    grad_error = (g - streamed.grad).abs().max().item()
    opt2.step()
    update_error = (full - streamed).abs().max().item()
    assert grad_error < 1e-12 and update_error < 1e-12
    return dict(status='PASS',max_gradient_error=grad_error,max_update_error=update_error,
                optimizer_steps=1,objects=2,views=2,candidates=[3,5],dtype='float64')

import argparse
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from dentatoothseg.config import load_config
from dentatoothseg.model import build_model
from dentatoothseg.data.synthetic import sample
from dentatoothseg.checkpoint import save, restore

def main():
    parser = argparse.ArgumentParser(description="One synthetic CUDA training step")
    parser.add_argument("--config", default="configs/smoke.toml")
    parser.add_argument("--resume")
    args = parser.parse_args()
    config = load_config(args.config)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    model = build_model(config).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"], momentum=0.9)
    step = restore(args.resume, model, optimizer, config) if args.resume else 0
    image, target = sample(config["resolution"])
    target = {key:value.cuda() for key,value in target.items() if isinstance(value,torch.Tensor)}
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = model([image.cuda()], [target])
    loss = sum(losses.values())
    assert torch.isfinite(loss), "Nonfinite loss"
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    parameter = model.roi_heads.mask_predictor.mask_fcn_logits.weight
    before = parameter.detach().clone()
    optimizer.step()
    assert not torch.equal(before, parameter), "Optimizer did not update mask head"
    model.eval()
    with torch.inference_mode():
        prediction = model([image.cuda()])[0]
    masks = prediction["masks"]
    assert masks.ndim == 4 and masks.shape[0] > 0 and masks.shape[1:] == (1, *image.shape[1:])
    assert torch.isfinite(masks).all()
    torch.cuda.synchronize()
    report = dict(forward=True, backward=True, optimizer_step=True, inference=True,
                  step=step+1, initialization="random", synthetic=True,
                  losses={key:value.item() for key,value in losses.items()},
                  predicted_masks=len(masks), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save("runs/smoke/last.pt",model,optimizer,config,step+1)
    restored_step = restore("runs/smoke/last.pt",model,optimizer,config)
    assert restored_step == step+1
    report["checkpoint_reload"] = True
    Path("reports/smoke.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    if "--experiment" in sys.argv:
        from dentatoothseg.experiment_cli import train_main
        train_main()
    else:
        main()

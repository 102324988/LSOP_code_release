
"""Test unconditional latent augmentation at two scales with paired training seeds."""
import argparse
import math
import time

import numpy as np
import torch

from archive_inputs import E0, HERE, read_weights
from audit_paths import diffusion_file, read_json, sha256_file, write_json
from distribution_metrics import clouds, metrics, scan_references
from m1_train_vae import VAE, ray_encodings
from m2_gen import ddim_sample
from m2_train import TimeMLP, get_beta_schedule


def fit(mu, scale, seed, epochs, alpha_bar, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((len(mu), 8, mu.shape[1]), dtype=np.float32)
    z = np.concatenate((mu[:, None], mu[:, None] + scale * noise), axis=1).reshape(-1, mu.shape[1])
    mean, std = z.mean(0, keepdims=True), z.std(0, keepdims=True) + 1e-3
    train = torch.from_numpy((z - mean) / std).to(device)
    denoiser = TimeMLP(mu.shape[1]).to(device)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=.001, weight_decay=1e-6)
    started = time.monotonic()
    for epoch in range(epochs):
        lr = .001 * (.03 + .97 * .5 * (1 + math.cos(math.pi * epoch / epochs)))
        optimizer.param_groups[0]["lr"] = lr
        order = torch.randperm(len(train), device=device)
        for idx in order.split(256):
            x0 = train[idx]
            t = torch.rand(len(idx), device=device)
            eps = torch.randn_like(x0)
            a = alpha_bar[(t * (len(alpha_bar) - 1)).long(), None]
            signal, noise_scale = a.sqrt(), (1 - a).sqrt()
            latent = signal * x0 + noise_scale * eps
            velocity = signal * eps - noise_scale * x0
            loss = (denoiser(latent, t) - velocity).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.)
            optimizer.step()
        if (epoch + 1) % 25 == 0 or epoch + 1 == epochs:
            print(seed, scale, epoch + 1, f"mse {loss.item():.4f}", f"seconds {time.monotonic()-started:.1f}", flush=True)
    return denoiser.eval(), torch.from_numpy(mean).to(device), torch.from_numpy(std).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7,19,42])
    parser.add_argument("--output", default="latent_noise_sensitivity.json")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    archive = E0 / "m2_latent_diff" / "mu_all.npy"
    hash_mu = sha256_file(archive)
    mu = np.load(archive).astype(np.float32)
    if mu.shape != (819,1024):
        raise ValueError(f"Unexpected train split latent shape {mu.shape}")
    config = read_json(diffusion_file("m2_latent_diff","meta.json"))
    vae = read_weights(VAE(dim_g=1024), E0 / config["m1_ckpt"] / "model.pt", device)
    _, _, alpha_bar = get_beta_schedule(config["T"])
    alpha_bar = alpha_bar.to(device)
    reference_names, references = scan_references()
    pe, directions = ray_encodings()
    pe = pe.to(device)
    scales = (.5,.05)
    out = {"epoch_budget":args.epochs,"train_seeds":args.seeds,"sampling_seed":260823206,
           "device_type":device.type,"scales":list(scales),"n_draws":90,"mean_latent_sha256":hash_mu,
           "reference_names":reference_names,"runs":[]}
    for seed in args.seeds:
        for scale in scales:
            denoiser, mean, std = fit(mu,scale,seed,args.epochs,alpha_bar,device)
            torch.manual_seed(out["sampling_seed"])
            z = ddim_sample(denoiser,alpha_bar,90,1024,50,"v",0.,device)
            samples = clouds(z * std + mean,vae,pe,directions.numpy(),out["sampling_seed"])
            result = {"train_seed":seed,"augmentation_std":scale,**metrics(samples,references)}
            print(result,flush=True)
            out["runs"].append(result)
            write_json(HERE / args.output,out)
            del denoiser


if __name__ == "__main__":
    main()

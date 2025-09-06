import os
import pickle
import torch
import numpy as np

from model.causalTGAN import load_model
from helper.utils import restore_feature_info

def synthetic(model_path, gen_num, device, save_path=None, checkpoint='checkpoints'):
    transformer, feature_info, causal_graph = restore_feature_info(model_path)
    model, exp_name = load_model(model_path, device, feature_info, transformer, checkpoint=checkpoint)

    if model.causal_controller is not None:
        model.causal_controller.set_causal_mechanisms_eval()
    if model.condGAN is not None:
        model.condGAN.generator.eval()

    r = []
    with torch.no_grad():
        for _ in range(int(np.ceil(gen_num/1000))):
            samples = model.sample(1000)
            r.append(samples.cpu())

    samples = torch.cat(r, dim=0)
    sample_df = transformer.inverse_transform(samples.data.numpy())

    save_path = os.path.join(model_path, 'generated_samples.csv') if save_path is None else save_path
    sample_df.to_csv(save_path, index=False)

if __name__ == '__main__':
    gen_num = 1000000
    device = torch.device('cuda:0')
    model_path = 'Testing/model_paper'
    save_path = "./results/CausalTGAN_syn_data.csv"
    synthetic(model_path, gen_num, device, save_path=save_path, checkpoint='checkpoints')


# 49: log kind of okay
# 51: root 4, good payments
# 52 and 53: still need to check

# 51: model dat we nemen
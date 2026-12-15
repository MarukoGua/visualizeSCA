import argparse

import optuna
import numpy as np
from sklearn.neighbors import KernelDensity
from optuna.distributions import IntDistribution
import matplotlib.pyplot as plt

# this is just for aligning hyper-parameter names to that appear in the origin paper
PARAM_DICT = {'channels' : 'num. channel', 
              'patch_size': 'emb. kernel size', 
              'embedding_pool': 'emb. pool kernel',  
              'embedding_stride':'emb. pool stride',
              'encoder_depths': 'enc. depth', 
              'encoder_kernel': 
              'enc. kernel size', 
              'encoder_pool_kernel': 'enc. pool kernel', 
              'encoder_pool_stride': 'enc. pool stride', 
              'mlp_depths': 'mlp depth', 
              'width': 'mlp width', 
              'dropout': 'dropout', 
              'hidden_act': 'actv'}

PARAM_DICT_REV = {v: k for k, v in PARAM_DICT.items()}

def get_study_info(study):
    trials = study.get_trials()
    x, y = [], []
    params, distributions = None, None

    actv = ['selu', 'relu', 'elu', 'leaky relu', 'swish']
    ind_2_actv = {i: a for i, a in enumerate(actv)}
    actv_2_ind = {a: i for i, a in ind_2_actv.items()}
    
    for trial in trials:
        if (trial.values is None ) or (trial.values[0] == 10000.0):
            continue
        
        param_val = trial.params
        param_val['hidden_act'] = actv_2_ind[param_val['hidden_act']]
        trial_obj = trial.values[0]

        if params is None:
            params = [k for k in param_val]
            distributions = [v for _, v in trial.distributions.items()]
        
        x.append([param_val[p] for p in params])
        y.append(trial_obj)

    return x, y, params, distributions

def fit_kdes(sorted_x, sorted_y, t1):
    _, dim = sorted_x.shape
    top_indices = np.where(sorted_y<=t1)
    if len(top_indices[0]) == 0:
        return None

    x_top = sorted_x[top_indices]
    
    kdes = dict()

    for d in range(dim):
        bandwidth = 5.0 if d not in [1, 2, 5, 6, 13] else 30
        top_kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(x_top[:, d][:, None])
        bottom_kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(sorted_x[:, d][:,None])
        kdes[d] = (top_kde, bottom_kde)
    return kdes


def fit_kde_params(x, y, params, distributions, qt, ft):
    order = np.argsort(y)
    y_sorted = np.array(y)[order]
    
    x_sorted = np.array(x)[order]
    _, dim = x_sorted.shape

    qt_y = y_sorted[int(np.floor(qt*y_sorted.shape[0]))]
    t = min(qt_y, ft)

    kdes = fit_kdes(x_sorted, y_sorted, t1=t)
    if kdes is None:
        return None
    pdf_dict = dict()
    
    for d in range(dim):
        dist = distributions[d]
        if isinstance(dist, IntDistribution):
            dx = np.linspace(dist.low, dist.high, 50)[:, None]
        elif params[d] == "dropout":
            dx = np.linspace(dist.low, dist.high, 50)[:, None]
        elif params[d] == "lr":
            dx = np.linspace(0.0, 0.01, 50)[:, None]     
        else:
            dx = np.linspace(1, len(dist.choices), 50)[:, None]

        top_kde, bottom_kde = kdes[d]
        pdf_top = np.exp(top_kde.score_samples(dx))
        pdf_bottom = np.exp(bottom_kde.score_samples(dx))
        pdf_dict[params[d]] = (dx, pdf_top.reshape(-1), pdf_bottom.reshape(-1))
    
    return pdf_dict

def parameter_importance(pdf_dict):
    hpi_dict = dict()
    for key, (dx, _top, _bottom) in pdf_dict.items():
        hpi = _bottom @ ((_top / _bottom - 1) ** 2)
        hpi_dict[key] = hpi
    return hpi_dict

def plot_hpi(hpi, pdf_dict, args):
    fig, axs = plt.subplots(2, 2, figsize=(15, 6.5))
    gs = axs[0,0].get_gridspec()

    for ax in axs[:, 0]:
        ax.remove()

    # axbig for bar plot of hyper-parameter importance
    axbig = fig.add_subplot(gs[:, 0])
    x, y = list(zip(*hpi))
    axbig.bar(x, y, color='#003f50')
    
    axbig.grid(axis='y')
    axbig.tick_params(axis='x', labelrotation=65, labelsize=18)
    axbig.set_xlabel('Parameters', fontsize=18)
    axbig.set_ylabel('Parameter Importance', fontsize=18)
    axbig.set_title(args.study_name, fontsize=20)

    for i, param in enumerate([x[0], x[-1]]):
        dx, top_kde, global_kde = pdf_dict[PARAM_DICT_REV[param]]
        axs[i, 1].plot(dx, top_kde, color='#003f50', label='top-set PDF')
        axs[i, 1].plot(dx, global_kde, linestyle='--', color='#003f50', label="global-set PDF")
        axs[i, 1].set_xlabel('Param. value', fontsize=18)
        axs[i, 1].grid(axis='y')
        axs[i, 1].set_ylabel('Estmated PDF', fontsize=18)

    axs[0, 1].set_title(f'The Most Important Param.: {x[0]}', fontsize=20)
    axs[1, 1].set_title(f'The Least Important Param.: {x[-1]}', fontsize=20)
    plt.tight_layout()

    lines_labels = [ax.get_legend_handles_labels() for ax in fig.axes[:1]]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]
    fig.legend(lines, labels, loc='lower center', ncol=2, fontsize=20, bbox_to_anchor=(0.77, 0.1))
    save_path = f'{args.fig_save_path}/hpi_visualize.png'
    fig.savefig(save_path, bbox_inches='tight')
    return save_path


def main(study, args):
    # retrieve parameter search records
    x, y, params, distributions = get_study_info(study)
    
    # fit top-quantile and bottom-quantile kdes for each hyper-parameter
    pdf_dict = fit_kde_params(x, y, params, distributions, qt=args.quantile, ft=args.fix)

    # compute hyper-parameter importance based on kdes
    hpi = parameter_importance(pdf_dict)
    hpi = {PARAM_DICT[k]: v for k, v in hpi.items() if k in PARAM_DICT}

    sorted_hpi = sorted(hpi.items(), key=lambda x: x[1], reverse=True)
    print('======Result of Hyper-parameter Quantification:======')
    for key, val in sorted_hpi:
        print(f'{key}: {val}')

    save_path = plot_hpi(sorted_hpi, pdf_dict, args)
    print(f'\n\n======Visualization results are output to {save_path}======')
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog = 'Quantification of Hyper-parameter Importance.',
    )

    parser.add_argument('--study_name', type=str, default='aeshd')
    parser.add_argument('--search_log_file', type=str, default='./result/aeshd/optuna_log.txt')
    parser.add_argument('--quantile', type=float, default=0.2)
    parser.add_argument('--fix', type=float, default=5.540)
    parser.add_argument('--fig_save_path', type=str, default='./result/aeshd')

    args = parser.parse_args()

    storage = optuna.storages.JournalStorage(
            optuna.storages.JournalFileStorage(args.search_log_file))
    study = optuna.study.load_study(study_name=args.study_name, storage=storage)


    main(study, args)
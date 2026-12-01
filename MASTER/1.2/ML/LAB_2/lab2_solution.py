# -*- coding: utf-8 -*-
'''
Lab #2: Neural network approximation Y = f(X1, X2).
Models: Out1 = f(In1, In3) [noisy + outliers] and Out2 = f(In1, In3) [clean].
Preprocessing (median filter + IQR capping) applied to noisy target to handle outliers.
Comprehensive metrics: MSE, MAE, RMSE, MAPE, R2, max error, relative error.
'''
import os, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ===========================================================================
# 1. Preprocessing utilities
# ===========================================================================
def median_filter(y, window=5):
    """Simple median filter (replaces scipy.signal.savgol_filter)."""
    half = window // 2
    y_pad = np.pad(y, (half, half), mode='edge')
    result = np.zeros_like(y)
    for i in range(len(y)):
        result[i] = np.median(y_pad[i:i + window])
    return result


def iqr_cap(y, multiplier=2.0):
    """Winsorize: clip values beyond Q1-m*IQR / Q3+m*IQR."""
    q1, q3 = np.percentile(y, 25), np.percentile(y, 75)
    iqr = q3 - q1
    lo, hi = q1 - multiplier * iqr, q3 + multiplier * iqr
    return np.clip(y, lo, hi), lo, hi


def preprocess_noisy(y_raw):
    """Apply median filter + IQR capping to noisy target."""
    y_smooth = median_filter(y_raw, window=7)
    y_capped, lo, hi = iqr_cap(y_smooth, multiplier=2.0)
    return y_capped.astype(np.float32)


# ===========================================================================
# 2. Data loading & splitting
# ===========================================================================
def load_and_split(data_path, target, features, preprocess=False,
                   test_size=0.10, seed=42):
    df = pd.read_csv(data_path, sep=r'\s+', engine='python')
    X = df[list(features)].values.astype(np.float32)
    y = df[target].values.astype(np.float32)

    if preprocess:
        y = preprocess_noisy(y)

    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))
    n_tr = int(len(X) * (1 - test_size))
    X_tr, X_te = X[idx[:n_tr]], X[idx[n_tr:]]
    y_tr, y_te = y[idx[:n_tr]], y[idx[n_tr:]]

    mx, sx = X_tr.mean(axis=0), X_tr.std(axis=0)
    my, sy = y_tr.mean(), y_tr.std()
    X_tr_s = (X_tr - mx) / sx
    X_te_s = (X_te - mx) / sx
    y_tr_s = (y_tr - my) / sy
    y_te_s = (y_te - my) / sy

    return {
        'X_tr': X_tr, 'X_te': X_te, 'y_tr': y_tr, 'y_te': y_te,
        'X_tr_s': X_tr_s, 'X_te_s': X_te_s,
        'y_tr_s': y_tr_s, 'y_te_s': y_te_s,
        'mx': mx, 'sx': sx, 'my': my, 'sy': sy,
        'features': features, 'target': target, 'n_total': len(df),
    }


# ===========================================================================
# 3. Model building
# ===========================================================================
def build_model(input_dim, hidden, activation='tanh', lr=0.002):
    model = keras.Sequential()
    model.add(layers.Dense(hidden[0], activation=activation,
                           input_shape=(input_dim,)))
    model.add(layers.BatchNormalization())
    for h in hidden[1:]:
        model.add(layers.Dense(h, activation=activation))
        model.add(layers.BatchNormalization())
    model.add(layers.Dense(1))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss=tf.keras.losses.Huber(delta=0.05),
    )
    return model


# ===========================================================================
# 4. Training with ensemble
# ===========================================================================
def train_ensemble(data, hidden, n_models=3, epochs=1000, patience=50):
    all_yp_te, all_yp_tr = [], []
    loss_curves = []

    for s in range(n_models):
        tf.keras.backend.clear_session()
        tf.random.set_seed(s)
        np.random.seed(s)

        model = build_model(2, hidden)
        es = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=patience, restore_best_weights=True)
        rlr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=15,
            min_lr=1e-6, verbose=0)

        hist = model.fit(
            data['X_tr_s'], data['y_tr_s'],
            epochs=epochs, batch_size=64,
            validation_data=(data['X_te_s'], data['y_te_s']),
            verbose=0, callbacks=[es, rlr],
        )

        yp_te = model.predict(data['X_te_s'], verbose=0).flatten()
        yp_tr = model.predict(data['X_tr_s'], verbose=0).flatten()
        yp_te = yp_te * data['sy'] + data['my']
        yp_tr = yp_tr * data['sy'] + data['my']

        all_yp_te.append(yp_te)
        all_yp_tr.append(yp_tr)
        loss_curves.append(hist.history['loss'])

    return {
        'y_tr_pred': np.mean(all_yp_tr, axis=0) if n_models > 1 else all_yp_tr[0],
        'y_te_pred': np.mean(all_yp_te, axis=0) if n_models > 1 else all_yp_te[0],
        'loss_curves': loss_curves,
        'model': model,  # last model for grid prediction
        'n_models': n_models,
    }


# ===========================================================================
# 5. Metrics (same as reference)
# ===========================================================================
def mape(y_true, y_pred, eps=1e-12):
    return float(np.mean(
        np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)) * 100.0)


def rel_err_mean_abs(y_true, y_pred, eps=1e-12):
    return float(np.mean(
        np.abs(y_pred - y_true) / np.maximum(np.abs(y_true), eps)))


def evaluate(y_true, y_pred):
    se = (y_true - y_pred) ** 2
    mse = float(np.mean(se))
    return {
        'MSE': mse,
        'MAE': float(np.mean(np.abs(y_true - y_pred))),
        'RMSE': float(np.sqrt(mse)),
        'MAPE_%': mape(y_true, y_pred),
        'R2': float(1 - np.sum(se) / np.sum(
            (y_true - np.mean(y_true)) ** 2)),
        'max_err': float(np.max(np.abs(y_true - y_pred))),
        'rel_err_mean_abs': rel_err_mean_abs(y_true, y_pred),
    }


# ===========================================================================
# 6. Visualization (mirrors reference code structure)
# ===========================================================================
def predict_grid(model, data, n=60):
    x1 = np.linspace(data['X_tr'][:, 0].min(),
                     data['X_tr'][:, 0].max(), n)
    x2 = np.linspace(data['X_tr'][:, 1].min(),
                     data['X_tr'][:, 1].max(), n)
    G1, G2 = np.meshgrid(x1, x2)
    grid_raw = np.column_stack([G1.ravel(), G2.ravel()])
    grid_s = (grid_raw - data['mx']) / data['sx']
    Z_s = model.predict(grid_s, verbose=0).flatten()
    Z = Z_s * data['sy'] + data['my']
    return G1, G2, Z.reshape(G1.shape)


def figure_surface(result, data, model_name):
    cfg_features = data['features']
    cfg_target = data['target']

    G1, G2, Z = predict_grid(result['model'], data, n=60)

    fig = plt.figure(figsize=(13, 5.5), num='Surface: ' + model_name)

    # Left: 3D surface + train/test points
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.plot_surface(G1, G2, Z, alpha=0.55, cmap='viridis',
                     linewidth=0, antialiased=True)
    ax1.scatter(data['X_tr'][:, 0], data['X_tr'][:, 1], data['y_tr'],
                s=4, c='tab:blue', label='train', alpha=0.6)
    ax1.scatter(data['X_te'][:, 0], data['X_te'][:, 1], data['y_te'],
                s=18, c='tab:red', label='test', edgecolor='k',
                linewidths=0.3)
    ax1.set_xlabel(cfg_features[0])
    ax1.set_ylabel(cfg_features[1])
    ax1.set_zlabel(cfg_target)
    ax1.set_title(model_name + ': approximation surface\n(rotate with mouse)')
    ax1.legend(loc='upper left', fontsize=8)

    # Right: signed relative error
    delta_tr = ((result['y_tr_pred'] - data['y_tr']) /
                np.maximum(np.abs(data['y_tr']), 1e-12))
    delta_te = ((result['y_te_pred'] - data['y_te']) /
                np.maximum(np.abs(data['y_te']), 1e-12))
    madt = float(np.mean(np.abs(delta_tr)))
    madte = float(np.mean(np.abs(delta_te)))
    max_abs = max(float(np.max(np.abs(delta_tr))),
                  float(np.max(np.abs(delta_te))))

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.scatter(data['X_tr'][:, 0], data['X_tr'][:, 1], delta_tr,
                s=4, c='#5b6ee1', alpha=0.55, edgecolors='none',
                label='train')
    ax2.scatter(data['X_te'][:, 0], data['X_te'][:, 1], delta_te,
                s=22, c='tab:red', edgecolor='k', linewidths=0.3,
                label='test')
    ax2.set_xlabel(cfg_features[0])
    ax2.set_ylabel(cfg_features[1])
    ax2.set_zlabel('Relative error')
    ax2.set_title(
        'Relative error\nMean_abs_train = {:.5f}, Mean_abs_test = {:.5f}'
        .format(madt, madte))
    ax2.set_zlim(-max_abs * 1.1, max_abs * 1.1)
    for pane in [ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane]:
        pane.set_facecolor((1, 1, 1, 0))
    ax2.grid(True)
    ax2.view_init(elev=18, azim=-60)
    ax2.legend(loc='upper left', fontsize=8)

    fig.tight_layout()
    return fig


def figure_loss_curves(all_results):
    fig, ax = plt.subplots(figsize=(8, 4.5), num='Loss curves')
    for name, entry in all_results:
        for i, lc in enumerate(entry['result']['loss_curves']):
            ax.plot(lc, alpha=0.5,
                    label=(name if i == 0 else None))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (Huber on scaled y)')
    ax.set_yscale('log')
    ax.set_title('Learning curves')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def figure_residuals(all_results):
    n = len(all_results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4),
                             squeeze=False, num='Residuals')
    for ax, (name, entry) in zip(axes[0], all_results):
        r = entry['result']
        d = entry['data']
        resid_tr = d['y_tr'] - r['y_tr_pred']
        resid_te = d['y_te'] - r['y_te_pred']
        ax.scatter(r['y_tr_pred'], resid_tr, s=6, alpha=0.5, label='train')
        ax.scatter(r['y_te_pred'], resid_te, s=22, c='tab:red',
                   edgecolor='k', linewidths=0.3, label='test')
        ax.axhline(0, color='k', linewidth=0.8)
        ax.set_xlabel('Predicted value')
        ax.set_ylabel('Residual (y - y_hat)')
        ax.set_title('Residuals: ' + name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ===========================================================================
# 7. Report
# ===========================================================================
def format_metrics_table(all_results):
    hdr = ('{:<22} {:<6} {:>12} {:>10} {:>10} {:>9} {:>9} {:>10} {:>12}'
           .format('Model', 'Set', 'MSE', 'MAE', 'RMSE', 'MAPE,%',
                   'R2', 'max|err|', 'rel_err_abs'))
    sep = '-' * len(hdr)
    lines = [hdr, sep]
    for name, entry in all_results:
        r = entry['result']
        for tag, m in [('train', r['metrics_train']),
                        ('test', r['metrics_test'])]:
            lines.append(
                ('{:<22} {:<6} {:>12.8f} {:>10.5f} {:>10.5f} '
                 '{:>9.3f} {:>9.4f} {:>10.5f} {:>12.5f}')
                .format(name, tag, m['MSE'], m['MAE'], m['RMSE'],
                        m['MAPE_%'], m['R2'], m['max_err'],
                        m['rel_err_mean_abs']))
    return '\n'.join(lines)


def diagnose_noise(all_results):
    rmses = [(name, entry['result']['metrics_train']['RMSE'])
             for name, entry in all_results]
    noisy = max(rmses, key=lambda t: t[1])[0]
    return ('Highest training RMSE: "' + noisy +
            '" - this model has noisier data with outliers.')


# ===========================================================================
# 8. Configs
# ===========================================================================
MODEL_SPECS = [
    {
        'name': 'Out1 (noisy, preprocessed)',
        'target': 'Out1',
        'features': ('In1', 'In3'),
        'hidden': (256, 128, 64),
        'preprocess': True,
        'n_ensemble': 3,
        'epochs': 1000,
    },
    {
        'name': 'Out2 (clean)',
        'target': 'Out2',
        'features': ('In1', 'In3'),
        'hidden': (128, 64),
        'preprocess': False,
        'n_ensemble': 1,
        'epochs': 600,
    },
]


# ===========================================================================
# 9. Main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path,
                    default=Path(r'C:\Users\okina\Desktop\4.dat'))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--save', type=Path, default=None)
    args = ap.parse_args()

    all_results = []

    for spec in MODEL_SPECS:
        print('\n' + '=' * 60)
        print('Training: ' + spec['name'])
        print('=' * 60)

        data = load_and_split(args.data, spec['target'], spec['features'],
                              preprocess=spec['preprocess'], seed=args.seed)
        print('Data: {} points total, {} train, {} test'.format(
            data['n_total'], len(data['y_tr']), len(data['y_te'])))

        result = train_ensemble(data, spec['hidden'],
                                n_models=spec['n_ensemble'],
                                epochs=spec['epochs'])
        result['metrics_train'] = evaluate(data['y_tr'],
                                           result['y_tr_pred'])
        result['metrics_test'] = evaluate(data['y_te'],
                                          result['y_te_pred'])

        all_results.append((spec['name'], {'result': result, 'data': data}))

        re_tr = result['metrics_train']['rel_err_mean_abs']
        re_te = result['metrics_test']['rel_err_mean_abs']
        print('  Train rel_err_abs: {:.5f}'.format(re_tr))
        print('  Test  rel_err_abs: {:.5f}'.format(re_te))
        print('  Test  MAE:         {:.5f}'.format(
            result['metrics_test']['MAE']))

    # Metrics table
    print('\n' + format_metrics_table(all_results))
    print('\n' + diagnose_noise(all_results))

    # Figures
    figs = []
    for name, entry in all_results:
        safe = name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '')
        figs.append(('surface_' + safe.lower(),
                     figure_surface(entry['result'], entry['data'], name)))

    figs.append(('loss_curves', figure_loss_curves(all_results)))
    figs.append(('residuals', figure_residuals(all_results)))

    # Optional save
    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
        for fname, fig in figs:
            fig.savefig(args.save / ('fig_' + fname + '.png'),
                        dpi=110, bbox_inches='tight')
        metrics_json = {}
        for name, entry in all_results:
            metrics_json[name] = {
                'metrics_train': entry['result']['metrics_train'],
                'metrics_test': entry['result']['metrics_test'],
                'n_train': int(len(entry['data']['y_tr'])),
                'n_test': int(len(entry['data']['y_te'])),
            }
        (args.save / 'metrics.json').write_text(
            json.dumps(metrics_json, ensure_ascii=False, indent=2),
            encoding='utf-8')
        print('\nFigures + metrics.json saved to: ' +
              str(args.save.resolve()))

    print('\nClose plot windows to finish.')
    plt.show()


if __name__ == '__main__':
    main()

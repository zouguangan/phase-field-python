"""Reconstruct the DG figures directly from computed CSV files."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter
from plot_smoothing import smooth_trace

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/figures"
OUTPUT.mkdir(parents=True, exist_ok=True)


def read_errors(folder):
    with (folder / "errors.csv").open() as stream:
        row = {key: float(value) for key, value in next(csv.DictReader(stream)).items()}
    for total, keys in [("u_L2", ["ux_L2","uy_L2"]),
                        ("q_L2", ["q11_L2","q22_L2","q12_mandel_L2"])]:
        assert np.isclose(row[total]**2, sum(row[k]**2 for k in keys), atol=1e-25)
    return row


def accuracy(n):
    space = ROOT / "results/coupled_accuracy"
    time = ROOT / "results" / ("temporal_exact" if n == 4 else f"temporal_N{n}")
    spatial = [read_errors(space/f"space_N{i}") for i in (5,10,20,40,80)]
    temporal = [read_errors(time/f"steps{i}") for i in (10,20,40,80,160)]
    assert all(row["N"] == n and np.isclose(row["T"], 1.) for row in temporal)
    assert all(np.isclose(row["h"], 1./row["N"]) for row in spatial)
    keys = ["u_L2","phi_L2","q_L2"]
    orders = {}
    for family, rows, axis, fields in [("spatial", spatial, "h", keys+["u_DG","phi_DG"]),
                                       ("temporal", temporal, "dt", keys)]:
        orders[family] = {}
        x = np.log([r[axis] for r in rows[1:]])
        for key in fields:
            y = np.array([r[key] for r in rows])
            assert np.all(np.isfinite(y)) and np.all(y > 0) and np.all(np.diff(y) < 0)
            orders[family][key] = float(np.polyfit(x, np.log(y[1:]), 1)[0])
        with (OUTPUT / (family + "_errors.csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(orders, indent=2))
    (OUTPUT / "orders.json").write_text(json.dumps(orders, indent=2))
    draw(spatial, temporal)


def error_panel(ax,rows,coordinate,keys,labels,title,order):
    x=np.array([r[coordinate] for r in rows])
    for key,label,color,marker in zip(keys,labels,['#1763ac','#ec5b38','#008f83'],['o','s','D']):
        ax.loglog(x,[r[key] for r in rows],color=color,marker=marker,
                  markerfacecolor='white',markeredgewidth=.7,markersize=3.8,lw=1.,label=label)
    ref=.5*min(rows[-1][key] for key in keys)*(x/x[-1])**order
    reference_label=r'$O(h)$' if order==1 else (r'$O(h^2)$' if coordinate=='h' else r'$O(\tau^2)$')
    ax.loglog(x,ref,'--',lw=.75,color='#6b7d9c',label=reference_label)
    if coordinate=='h' and len(keys)==3:
        ax.loglog(x,.65*rows[-1]['q_L2']*(x/x[-1]),':',lw=.85,color='#65706b',label=r'$O(h)$')
    ax.set(xlabel='$h$' if coordinate=='h' else r'$\tau$',
           ylabel='DG error' if order==1 else '$L^2$ error')
    ax.set_title(title,fontsize=9.,pad=5.)
    ax.xaxis.set_major_locator(FixedLocator(x[::-1]))
    ax.set_xticklabels([r'$1/%d$'%round(1/v) for v in x[::-1]])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8,frameon=False,loc='best',handlelength=2.,labelspacing=.3)
    ax.grid(alpha=.2,lw=.5)
    ax.tick_params(labelsize=9.5,direction='out',length=2,pad=2)
    for spine in ax.spines.values():spine.set_linewidth(.6)


def draw(spatial,temporal):
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':11,'mathtext.fontset':'stix'})
    labels=[r'$\mathbf{u}_h$',r'$\phi_h$',r'$\mathbf{Q}_h$']
    fig,axes=plt.subplots(1,3,figsize=(10.,3.0))
    fig.subplots_adjust(left=.065,right=.99,bottom=.20,top=.89,wspace=.36)
    error_panel(axes[0],spatial,'h',['u_L2','phi_L2','q_L2'],labels,'(a) Spatial $L^2$ error',2)
    error_panel(axes[1],spatial,'h',['u_DG','phi_DG'],labels[:2],'(b) Spatial DG error',1)
    error_panel(axes[2],temporal,'dt',['u_L2','phi_L2','q_L2'],labels,'(c) Temporal $L^2$ error',2)
    for ext in ('pdf','png'):
        fig.savefig(str(OUTPUT/('dg_errors_row.'+ext)),bbox_inches='tight',dpi=220)
    plt.close(fig)


plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9,
                     'mathtext.fontset': 'stix',
                     'axes.linewidth': .6, 'savefig.bbox': 'tight'})


def plot_row(axes,dim):
    d = np.genfromtxt(ROOT / 'results/dg_verified' / f'{dim}d' / 'diagnostics.csv',
                      delimiter=',', names=True)
    series = [d['E_modified']/d['E_modified'][0], d['E_G'][1:]/d['E_G'][1],
              d['jump_u'][1:], d['jump_phi'][1:]]
    curves = [(0, 'One-level energy', '#1763ac', '-', 'o'),
              (0, 'Two-level energy', '#d27624', '--', 's'),
              (1, r'$J_u^n$', '#1763ac', '-', 'o'),
              (1, r'$J_\phi^n$', '#008f83', '--', 'D')]
    for y, (panel, label, color, style, marker) in zip(series, curves):
        x = d['time'][-len(y):]
        samples = np.column_stack((x, y))
        displayed = np.column_stack(smooth_trace(x, y, logarithmic=(panel == 1)))
        ax = axes[panel]
        if panel == 1:
            ax.set_yscale('log')
        ax.plot(displayed[:, 0], displayed[:, 1], color=color,
                linestyle=style, lw=1.25, label=label)
        values = np.maximum(samples[:, 1], 1.e-18) if panel == 1 else samples[:, 1]
        if panel == 1:
            ax.plot(samples[:, 0], values, linestyle='None', marker=marker,
                    markevery=max(1, len(values)//8), markersize=3.,
                    markerfacecolor='white', markeredgewidth=.7, color=color)
    axes[0].set(xlabel='$t_n$', ylabel='Normalized energy', ylim=(0., 1.04))
    axes[1].set(xlabel='$t_n$', ylabel='Squared DG jump seminorm')
    axes[0].text(.035,.075,'%dD'%dim,transform=axes[0].transAxes,fontsize=9)
    for ax in axes:
        final_time = max(float(line.get_xdata()[-1]) for line in ax.lines)
        ax.set_xticks(np.linspace(0., final_time, 5))
        ax.legend(fontsize=7.5, frameon=False, handlelength=2.8)
        ax.tick_params(labelsize=8, direction='out', length=2, width=.6, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.65)
        ax.grid(alpha=.18, linewidth=.5)


def render():
    fig,axes=plt.subplots(2,2,figsize=(8.6,4.65),sharex=True)
    fig.subplots_adjust(left=.08,right=.985,bottom=.11,top=.94,wspace=.28,hspace=.16)
    plot_row(axes[0],2)
    plot_row(axes[1],3)
    axes[0,0].set_title('Modified energy',fontsize=9)
    axes[0,1].set_title('Interface jumps',fontsize=9)
    for ax in axes[0]:ax.set_xlabel('')
    fig.savefig(str(OUTPUT / 'dg_combined_checks.pdf'))
    fig.savefig(str(OUTPUT / 'dg_combined_checks.png'), dpi=190)
    plt.close(fig)
    print('Updated combined 2D/3D energy and jump figure; energy lines have no markers.')



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study', choices=('accuracy', 'energy'))
    parser.add_argument('--time-n', type=int, default=4)
    args = parser.parse_args()
    if args.study == 'accuracy':
        if args.time_n != 4:
            OUTPUT = OUTPUT / f"temporal_N{args.time_n}"
            OUTPUT.mkdir(exist_ok=True)
        accuracy(args.time_n)
    else:
        render()

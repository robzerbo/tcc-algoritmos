import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import gaussian_kde

# ── Tema global ────────────────────────────────────────────────────────────────
PALETTE = {
    'hist':    '#2E86AB',
    'kde':     '#E84855',
    'box_face':'#F5F0E8',
    'box_med': '#E84855',
    'box_whis':'#2E86AB',
    'median_line': '#E84855',
    'grid':    '#E0DDD8',
    'bg':      '#FAFAF8',
    'text':    '#1A1A2E',
    'subtext': '#6B6B7B',
}

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.facecolor':    PALETTE['bg'],
    'figure.facecolor':  PALETTE['bg'],
    'axes.edgecolor':    PALETTE['grid'],
    'axes.grid':         True,
    'grid.color':        PALETTE['grid'],
    'grid.linewidth':    0.6,
    'grid.alpha':        0.8,
    'xtick.color':       PALETTE['subtext'],
    'ytick.color':       PALETTE['subtext'],
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'axes.labelsize':    10,
    'axes.labelcolor':   PALETTE['text'],
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.spines.left':  False,
    'axes.spines.bottom':False,
})

# ── Rótulos amigáveis ──────────────────────────────────────────────────────────
LABELS = {
    'NU_NOTA_MT':      'Matemática',
    'NU_NOTA_CN':      'Ciências da Natureza',
    'NU_NOTA_CH':      'Ciências Humanas',
    'NU_NOTA_LC':      'Linguagens e Códigos',
    'NU_NOTA_REDACAO': 'Redação',
}

# ── Função principal ───────────────────────────────────────────────────────────
def mostraGraficos(df, notas):
    for col in notas:
        dados = df[col].dropna()
        label = LABELS.get(col, col)

        fig = plt.figure(figsize=(14, 6), facecolor=PALETTE['bg'])
        fig.suptitle(
            f'Distribuição de Notas — {label}',
            fontsize=14, fontweight='bold',
            color=PALETTE['text'], y=0.98
        )

        gs = gridspec.GridSpec(
            1, 3,
            figure=fig,
            wspace=0.35,
            width_ratios=[2, 1.2, 1.6],
            top=0.88,
            bottom=0.18,
        )

        # ── 1. Histograma ──────────────────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0])
        n, bins, patches = ax1.hist(
            dados, bins=50,
            color=PALETTE['hist'], alpha=0.85, edgecolor='white', linewidth=0.4
        )
        ax1.set_title('Histograma', fontsize=10, color=PALETTE['subtext'], pad=8)
        ax1.set_xlabel('Nota')
        ax1.set_ylabel('Frequência')
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f'{int(x):,}'.replace(',', '.')
        ))

        # linha da mediana
        med = dados.median()
        ax1.axvline(med, color=PALETTE['median_line'], lw=1.5,
                    linestyle='--', alpha=0.9, label=f'Mediana: {med:.0f}')
        ax1.legend(fontsize=8, framealpha=0, labelcolor=PALETTE['subtext'])

        # ── 2. Boxplot ─────────────────────────────────────────────────────────
        ax2 = fig.add_subplot(gs[1])
        bp = ax2.boxplot(
            dados, vert=True, patch_artist=True,
            widths=0.5,
            boxprops=dict(facecolor=PALETTE['box_face'],
                          color=PALETTE['box_whis'], linewidth=1.2),
            medianprops=dict(color=PALETTE['box_med'], linewidth=2),
            whiskerprops=dict(color=PALETTE['box_whis'], linewidth=1.2,
                              linestyle='--'),
            capprops=dict(color=PALETTE['box_whis'], linewidth=1.5),
            flierprops=dict(marker='o', markersize=2,
                            markerfacecolor=PALETTE['hist'],
                            markeredgecolor='none', alpha=0.3),
        )
        ax2.set_title('Boxplot', fontsize=10, color=PALETTE['subtext'], pad=8)
        ax2.set_ylabel('Nota')
        ax2.set_xticks([])

        # estatísticas no rodapé do boxplot
        q1, q3 = dados.quantile(0.25), dados.quantile(0.75)
        stats_txt = (f'Mín: {dados.min():.0f}  |  Q1: {q1:.0f}\n'
                     f'Med: {med:.0f}  |  Q3: {q3:.0f}  |  Máx: {dados.max():.0f}')
        ax2.text(0.5, -0.18, stats_txt, transform=ax2.transAxes,
                 ha='center', va='top', fontsize=7.5,
                 color=PALETTE['subtext'])

        # ── 3. KDE ────────────────────────────────────────────────────────────
        ax3 = fig.add_subplot(gs[2])
        kde = gaussian_kde(dados, bw_method='scott')
        x_range = np.linspace(dados.min(), dados.max(), 500)
        y_kde   = kde(x_range)

        ax3.plot(x_range, y_kde, color=PALETTE['kde'], linewidth=2)
        ax3.fill_between(x_range, y_kde, alpha=0.12, color=PALETTE['kde'])
        ax3.axvline(med, color=PALETTE['median_line'], lw=1.5,
                    linestyle='--', alpha=0.9)
        ax3.set_title('Densidade (KDE)', fontsize=10, color=PALETTE['subtext'], pad=8)
        ax3.set_xlabel('Nota')
        ax3.set_ylabel('Densidade')
        ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.4f'))

        plt.savefig(
            f'distribuicao_{col}.png',
            dpi=150, bbox_inches='tight',
            facecolor=PALETTE['bg']
        )
        plt.close()


# ── Execução ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    nome_base = 'BASE_C1'
    df = pd.read_csv(
        nome_base + '.csv',
        encoding='latin1',
        sep=';'
    )

    notas = [
        'NU_NOTA_MT',
        'NU_NOTA_CN',
        'NU_NOTA_CH',
        'NU_NOTA_LC',
        'NU_NOTA_REDACAO',
    ]

    mostraGraficos(df, notas)
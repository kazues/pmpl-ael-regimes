#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figS5_detection_criteria.py
===========================
Figure S5: contribution of the two detection criteria (Text S1). Each point is
one of the event days, placed by its robust z scores of the day-to-day
difference and of the level.

Input: aerosol_only_best_events_by_year_qabs08.csv from 01_detect_events.py
(the event days of the per-year optimum, which is (1.6, 1.8, 0.7) in every year).

  python src/figS5_detection_criteria.py \
      --events outputs/detection/aerosol_only_best_events_by_year_qabs08.csv
"""
import argparse, csv, collections
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--events', default='outputs/detection/aerosol_only_best_events_by_year_qabs08.csv')
ap.add_argument('--out', default='outputs/figures/figureS5_detection_criteria.png')
args = ap.parse_args()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.grid': True, 'grid.alpha': .25, 'grid.linestyle': ':',
                     'axes.spines.top': False, 'axes.spines.right': False})

r = list(csv.DictReader(open(args.events, encoding='utf-8')))
zd = np.array([float(x['rZ_diff']) for x in r])
zl = np.array([float(x['rZ_level']) for x in r])
tp = np.array([x['event_type'] for x in r])
cnt = collections.Counter(tp)

# palette deliberately different from the regime colours used in Figs 2-4
PURPLE, GREEN, DARK = '#7A4E9E', '#2CA25F', '#252525'

fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=300)
for name, lab, col in [
        ('diff_spike', f'Criterion (a) only  ({cnt["diff_spike"]} days)',  PURPLE),
        ('level_anom', f'Criterion (b) only  ({cnt["level_anom"]} days)',  GREEN),
        ('both',       f'Both criteria  ({cnt["both"]} days)',            DARK)]:
    m = tp == name
    ax.scatter(zd[m], zl[m], s=30, color=col, alpha=.75, label=lab, edgecolor='none')

ax.axvline(1.6, color=PURPLE, ls='--', lw=1.5)
ax.axhline(1.8, color=GREEN, ls='--', lw=1.5)
ax.text(1.75, -5.05, r'$z_{\mathrm{diff}} = 1.6$', color=PURPLE, fontsize=11, va='bottom')
ax.text(-5.7, 2.05, r'$k_{\mathrm{level}} = 1.8$', color=GREEN, fontsize=11)

ax.set_xlabel(r'Robust $z$-score of the day-to-day difference, $Z(\Delta a)$')
ax.set_ylabel(r'Robust $z$-score of the level, $Z(a)$')
ax.set_title('Contribution of the two detection criteria\n'
             f'({len(r)} event days, 2016–2022)', fontsize=12.5)
ax.legend(fontsize=10.5, loc='upper right', framealpha=.95)
fig.tight_layout()
fig.savefig(args.out, dpi=300, bbox_inches='tight')
print('written', dict(cnt), 'total', len(r))

# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.16.7
#   kernelspec:
#     display_name: pyFlow
#     language: python
#     name: pyflow
# ---

# +
import os
from glob import iglob

import flowkit as fk
from scipy.stats.mstats import gmean
import scanpro
import pandas as pd
import numpy as np
from scipy import stats

from umap import UMAP
from sklearn.neighbors import KNeighborsClassifier

import networkx as nx
import igraph as ig
import leidenalg as la

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import seaborn as sns
import seaborn.objects as so

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['figure.dpi'] = 600
# -

exec(open('../scripts/celltype_annotation.py').read())

# ## Prepare Data

# +
mdt = pd.read_csv('../datasets/Table_CD4_CD8.csv', index_col=0, names=['sampleName','CD3+Counts','Label','CD4+Counts','CD8+Counts'],usecols=[0,1,2,3,4],skiprows=1).assign(Counts=lambda df: df['CD4+Counts']+df['CD8+Counts'])

data = fk.Sample('../data/concat_CD4_CD8_1.fcs')

transforms = {}
for pns,(channel_number,pnn,pnr) in data.channels.set_index('pns').loc[lambda df:df.index!='',:][['channel_number','pnn','pnr']].iterrows():
    transforms[pnn] = fk.transforms.WSPBiexTransform(pns, width=-100, max_value=pnr)

data.apply_transform(transforms)

# +
colnames = [pns if pns!='' else pnn for pnn, pns in zip(data.pnn_labels, data.pns_labels)]

dt = data.as_dataframe(source='raw', col_names=colnames)
dt_xform = data.as_dataframe(source='xform', col_names=colnames)

labelMapper = (dt
    .groupby('Treatment')
    .size()
    .to_frame('Counts')
    .reset_index()
    .merge(mdt, how='left', on='Counts')
    .set_index('Treatment')
              )['Label']


dt = dt.assign(Treatment=lambda df: df.Treatment.map(labelMapper))
dt = dt.assign(**dt.Treatment.str.extract('([A-Z]+)(\d+)', expand=True).rename(columns={0:'T',1:'Replicate'}).to_dict(orient='series'))

metadata = dt.loc[:, ~dt.dtypes.eq(float)]
dt = dt.loc[:, dt.dtypes.eq(float)]

dt_xform = dt_xform[dt.columns]
# -

# ## Compute Embeddings

# +
if not os.path.exists('../analysis/embeddings.csv'):

    umap_model = UMAP(n_neighbors=30, min_dist=.05, spread=1, learning_rate=3., metric='euclidean')
    knn = KNeighborsClassifier(n_neighbors=30, weights='distance')
    
    cols2use = ['CD45RA','CD4','CD62L','FOXP3','CD8']
    # cols2use = ['TCF1','CD45RA','ICOS','FASL','CD39','LAG3','CD4','PD1','Ki67','CD62L','FOXP3','TIM3','TIGIT','CD69','CD8']
    
    X = dt.groupby([metadata.T,metadata.Replicate],observed=True, as_index=False,group_keys=False).apply(lambda df: df.sample(2000, random_state=1612))
    X_xform = dt_xform.loc[X.index,:]

    ### Embeddings ###
    umap_model.fit(X_xform[cols2use])
    
    dt_embeddings = pd.DataFrame(umap_model.transform(dt_xform[cols2use]), columns=['umap1','umap2'])
    dt_embeddings.to_csv('../analysis/embeddings.csv')

    ### Clustering ###
    G = ig.Graph.from_networkx(nx.from_scipy_sparse_array(umap_model.graph_))
    partitions = la.find_partition(G, la.CPMVertexPartition, resolution_parameter = 4E-4)

    knn.fit(umap_model.embedding_, partitions.membership)

    dt_clusters = pd.Series(knn.predict(dt_embeddings.values))
    dt_clusters.to_csv('../analysis/membership.csv')

else:
    dt_embeddings = pd.read_csv('../analysis/embeddings.csv', index_col=0)
    dt_clusters = pd.read_csv('../analysis/membership.csv', index_col=0, names=['Index','membership'], header=0)
# -

# ## Run ACDC

# +
import json

markerfile = {
    'CD4' : dict(expressed= ['CD4'], not_expressed=['CD8','FOXP3'], parent='root'),
    'CD8' : dict(expressed= ['CD8'], not_expressed=['CD4','FOXP3'], parent='root'),
    'FOXP3' : dict(expressed= ['CD4','FOXP3'], not_expressed=['CD8'], parent='root'),
    'CD4_Naive' : dict(expressed=['CD62L','CD45RA'], not_expressed=[], parent='CD4'),
    'CD4_Tcm' : dict(expressed=['CD62L'], not_expressed=['CD45RA'], parent='CD4'),
    'CD4_Tem' : dict(expressed=[], not_expressed=['CD45RA','CD62L'], parent='CD4'),
    'CD4_Temra' : dict(expressed=['CD45RA'], not_expressed=['CD62L'], parent='CD4'),
    'CD8_Naive' : dict(expressed=['CD62L','CD45RA'], not_expressed=[], parent='CD8'),
    'CD8_Tcm' : dict(expressed=['CD62L'], not_expressed=['CD45RA'], parent='CD8'),
    'CD8_Tem' : dict(expressed=[], not_expressed=['CD45RA','CD62L'], parent='CD8'),
    'CD8_Temra' : dict(expressed=['CD45RA'], not_expressed=['CD62L'], parent='CD8'),
    'Treg_Naive' : dict(expressed=['CD45RA'], not_expressed=[], parent='FOXP3'),
    'Treg' : dict(expressed=[], not_expressed=['CD45RA'], parent='FOXP3'),
}

# +
if not os.path.exists('../analysis/annotations.csv'):
    models = train_classifier(dt_xform, markerfile, mst=0.95, fbt=0.80, ast=0.1, n_components=2, expr_threshold=0, grouper=metadata.Treatment, sample=.1, max_n=2500, min_n=100, seed=1612)
    predictions = run_classification(dt_xform, models)
    predicted_classes = predictions.agg(lambda s: s.dropna().iloc[-1], axis=1)
    predicted_classes.to_csv('../analysis/annotations.csv')

else:
    predicted_classes = pd.read_csv('../analysis/annotations.csv', index_col=0)

metadata['Annotation'] = predicted_classes

# +
cl2col = {
    'CD4_Naive' : '#D0B83E',
    'CD4_Tcm' : '#D7BCE8',
    'CD4_Tem' : '#6E7487',
    'CD4_Temra' : '#43C1F6',
    'CD8_Naive' : '#D0B83E',
    'CD8_Tcm' : '#D7BCE8',
    'CD8_Tem' : '#6E7487',
    'CD8_Temra' : '#43C1F6',
    'Treg_Naive' : '#D0B83E',
    'Treg' : '#6E7487',    
        
}

# +
x='CD62L'
y='CD45RA'

for M in ['CD4','CD8']:
    
    fig,ax = plt.subplots(figsize=(4,3))
    
    for g,group in dt_xform.loc[metadata.Annotation.str.startswith(M),:].groupby(metadata.Annotation,observed=True):
        ax.scatter(group[x], group[y], c=cl2col[g], s=.1, linewidth=0, label=g, rasterized=True)
    
    ax.legend(markerscale=25, bbox_to_anchor=(1.2,0,.1,1), loc=10, frameon=False)
    ax.set_xlabel(x, fontsize=12, fontweight='bold')
    ax.set_ylabel(y, fontsize=12, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.set_title(f"{M}+ populations", fontsize=18, fontweight='bold', ha='right')
    
    fig.tight_layout()
    fig.savefig(f"../analysis/figures/SCATTERPLOT_{M}_populations_{x}vs{y}.pdf", bbox_inches='tight')
    fig.show()

# +
x='FOXP3'
y='CD45RA'



fig,ax = plt.subplots(figsize=(4,3))

for g,group in dt_xform.loc[metadata.Annotation.str.startswith('Treg'),:].groupby(metadata.Annotation,observed=True):
    ax.scatter(group[x], group[y], c=cl2col[g], s=.5, linewidth=0, label=g, rasterized=True)

ax.legend(markerscale=10, bbox_to_anchor=(1.2,0,.1,1), loc=10, frameon=False)
ax.set_xlabel(x, fontsize=12, fontweight='bold')
ax.set_ylabel(y, fontsize=12, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.suptitle(f"Treg populations", fontsize=18, fontweight='bold', ha='right')
fig.tight_layout()
fig.savefig(f"../analysis/figures/SCATTERPLOT_Treg_populations_{x}vs{y}.pdf", bbox_inches='tight')
fig.show()
# -

# ## Explore

# for col in ['FOXP3','CD4','CD8','CD62L','CD45RA']:
for col in data.channels['pns'].loc[lambda s: s.ne('')]:
    cm = 'seismic'
    
    y = dt_xform[col].values
    idx = np.argsort(y)
    
    m = ScalarMappable(Normalize(y.min(), y.max()), cmap=cm)
    
    fig,ax=plt.subplots(figsize=(6,6))

    ax.axis('off')
    ax.axis('equal')
    
    ax.scatter(*dt_embeddings.values[idx,:].T, s=.1, c=y[idx], linewidth=0, cmap=cm, rasterized=True)
    
    fig.colorbar(m, ax=ax, shrink=.5)
    fig.suptitle(col, fontsize=18, fontweight='bold', ha='right')
    fig.savefig(f"../analysis/figures/UMAP_{col}.pdf", bbox_inches='tight')
    fig.show()

# +
from matplotlib.colors import to_hex

levels = [
    'HD1', 'HD2', 'HD3', 'HD4', 'HD5','HD6', 'HD7', 'HD8', 'HD9', 'HD10', 'HD11', 'HD12', 'HD13', 'HD14', 'HD15',
    'DMD1', 'DMD2', 'DMD3', 'DMD4', 'DMD5', 'DMD6', 'DMD7', 
]
nlevel = len(levels)

sample2col = dict(zip(levels, plt.get_cmap('rainbow')(np.linspace(0,1, nlevel))))
sample2col = {k:to_hex(v) for k,v in sample2col.items()}

fig,ax=plt.subplots(figsize=(6,6))

ax.axis('equal')
ax.axis('off')

for g,group in dt_embeddings.groupby(metadata.Treatment.astype('category').cat.reorder_categories(levels), observed=True):
    ax.scatter(*group.values.T, s=.05, linewidth=0, label=g, color=sample2col[g], rasterized=True)
ax.legend(markerscale=25, bbox_to_anchor=(1.1,0,.1,1), loc=10)

fig.savefig(f"../analysis/figures/UMAP_sampleIntegration.pdf", bbox_inches='tight')
fig.show()

# +
fig,ax=plt.subplots(figsize=(6,6))

ax.axis('equal')
ax.axis('off')

for g,group in dt_embeddings.groupby(metadata.Annotation):
    if g == 'unknown':
        continue
    ax.scatter(*group.values.T, s=.05, linewidth=0, label=g, color=cl2col[g], rasterized=True)
    ax.annotate(g, group.median(axis=0), fontweight='bold', ha='center')

fig.savefig(f"../analysis/figures/UMAP_Annotation.pdf", bbox_inches='tight')
fig.show()

# +
dt2plot = (dt
        # [cols2use]
        # .pipe(lambda df: df - df.min())
        [['TCF1', 'CD45RA', 'ICOS','FASL', 'CD39', 'LAG3','PD1', 'Ki67', 'CD62L','FOXP3', 'TIM3', 'TIGIT', 'CD69']]
        .groupby([metadata['T'],metadata['Replicate'],metadata['Annotation']], observed=True)
        .agg('mean')
        .melt(ignore_index=False, var_name='Marker', value_name='MFI')
        .reset_index()
)

Cl_hmap_data = dt2plot.loc[lambda df: df.Annotation.str.startswith(('CD4','Treg')),:].pivot_table(values='MFI', index='Annotation', columns='Marker', aggfunc='median',fill_value=0)

M = Cl_hmap_data.abs().max().max()

fig,ax = plt.subplots(figsize=(10, 5))

sns.heatmap(
    Cl_hmap_data.pipe(lambda df: (df-df.mean(axis=0))/df.std(axis=0)).loc[:,['CD45RA', 'CD62L', 'TCF1', 'TIGIT', 'CD39', 'CD69', 'FASL', 'FOXP3', 'ICOS', 'Ki67','LAG3', 'PD1', 'TIM3']],
    robust=True,
    cbar_kws=dict(shrink=.5),
    ax=ax,
    square=True, cmap='seismic',
)
ax.set_yticklabels(ax.get_yticklabels(), fontdict=dict(fontsize=12, ha='right',va='center'))
ax.set_ylabel(ax.get_ylabel(), labelpad=5, fontdict=dict(fontsize=18, ha='right',va='center'))
ax.set_xticklabels(ax.get_xticklabels(), fontdict=dict(fontsize=12, ha='center',va='top'))
ax.set_xlabel(ax.get_xlabel(), labelpad=15, fontdict=dict(fontsize=18, ha='left',va='center'))

fig.savefig(f"../analysis/figures/HMAP_CD4_MFI.pdf", bbox_inches='tight')

fig.show()

# +
dt2plot = (dt
        # [cols2use]
        # .pipe(lambda df: df - df.min())
        [['TCF1', 'CD45RA', 'ICOS','FASL', 'CD39', 'LAG3','PD1', 'Ki67', 'CD62L','FOXP3', 'TIM3', 'TIGIT', 'CD69']]
        .groupby([metadata['T'],metadata['Replicate'],metadata['Annotation']], observed=True)
        .agg('mean')
        .melt(ignore_index=False, var_name='Marker', value_name='MFI')
        .reset_index()
)

Cl_hmap_data = dt2plot.loc[lambda df: df.Annotation.str.startswith(('CD8')),:].pivot_table(values='MFI', index='Annotation', columns='Marker', aggfunc='median',fill_value=0)

M = Cl_hmap_data.abs().max().max()

fig,ax = plt.subplots(figsize=(10, 5))

sns.heatmap(
    Cl_hmap_data.pipe(lambda df: (df-df.mean(axis=0))/df.std(axis=0)).loc[:,['CD45RA', 'CD62L', 'TCF1', 'TIGIT', 'CD39', 'CD69', 'FASL', 'FOXP3', 'ICOS', 'Ki67','LAG3', 'PD1', 'TIM3']],
    robust=True,
    cbar_kws=dict(shrink=.5),
    ax=ax,
    square=True, cmap='seismic',
)
ax.set_yticklabels(ax.get_yticklabels(), fontdict=dict(fontsize=12, ha='right',va='center'))
ax.set_ylabel(ax.get_ylabel(), labelpad=5, fontdict=dict(fontsize=18, ha='right',va='center'))
ax.set_xticklabels(ax.get_xticklabels(), fontdict=dict(fontsize=12, ha='center',va='top'))
ax.set_xlabel(ax.get_xlabel(), labelpad=15, fontdict=dict(fontsize=18, ha='left',va='center'))

fig.savefig(f"../analysis/figures/HMAP_CD8_MFI.pdf", bbox_inches='tight')
fig.show()

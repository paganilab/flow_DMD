import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

### Define helper class
class SOMmelier:

    def __init__(self, xdim=10, ydim=10, rlen=5, distf=2):

        self.xdim = xdim
        self.ydim = ydim
        self.rlen = rlen
        self.distf = distf
        self.trainedSOM = None


    def train(self, X, **kwargs):
        from pyFlowSOM import som
        node_output = som(X, xdim=self.xdim, ydim=self.ydim, rlen=self.rlen, **kwargs)
        self.trainedSOM = node_output
        return(None)


    def cluster(self, X):
        from pyFlowSOM import map_data_to_nodes
        if not self.trainedSOM:
            self.train(X)
        return(map_data_to_nodes(self.trainedSOM, X, self.distf))

### Define Functions

def compute_marker_model(df, channels, threshold=None, n_components=3, grouper=None, sample=None, random_state=1612):

    from sklearn.model_selection import GridSearchCV
    from sklearn.mixture import GaussianMixture as GMM
    
    marker_model = {}
    grid_search = GridSearchCV(GMM(covariance_type='full'), param_grid={"n_components": list(range(2,n_components+1))}, scoring = lambda estimator,x: -estimator.bic(x))
    
    for marker in channels:
        t = threshold if threshold else df[marker].min()
        if sample is not None and grouper is not None:
            x = df[marker].groupby(grouper).apply(lambda s: s.loc[s>t].sample(frac=sample, random_state=random_state)).values
        elif sample is not None and grouper is None:
            x = df[marker].loc[lambda s: s>t].sample(frac=sample).values
        else:
            x = df[marker].loc[lambda s: s>t].values

        gmm = grid_search.fit(x.reshape(-1,1)).best_estimator_
        idx = gmm.means_.argsort(axis=0)[-2:]

        marker_model[marker] = {'means':gmm.means_[idx][:,:,0], 'cov':gmm.covariances_[idx][:,:,0], 'weights':gmm.weights_[idx][:,0], 'precisions_cholesky':gmm.precisions_cholesky_[idx][:,:,0]}

    return(marker_model)

def _compute_threshold(model):
    """
    Given a 1D 2-gaussian Mixture Model parameters, identifies critical point [i.e. where P(theta = 1|x) = P(theta = 0|x)] and local slope of confidence

    Input:
        model: a Dict with keys=['means','cov','weights'] detailig the model parameters

    Output:
        tuple of (xroot:float, slope:float) where xroot is the location of the critical point, slope is the slope of the decision boundary at the critical point
    """
    mus, sigmas, ws, choleskys = model.values()
    
    a = (-0.5 / sigmas[0] + 0.5 /sigmas[1])
    b = mus[0] / sigmas[0] - mus[1] / sigmas[1]
    c = 0.5 * (-mus[0] **2 / sigmas[0] + mus[1] ** 2 / sigmas[1]) + np.log(ws[0] / ws[1]) + 0.5 * np.log(sigmas[1] / sigmas[0])
    xroot = (-b - np.sqrt(b ** 2 - 4.0 * a * c) ) / (2.0 * a)
    slope = 0.5 * (xroot - mus[0]) / sigmas[0] - 0.5 * (xroot - mus[1]) / sigmas[1]
    return xroot.ravel(), slope.ravel()

def _marker_score_fun(x, model):

    xroot,slope = _compute_threshold(model)
    y = np.exp((x-xroot)*slope)
    p = y/(y+1)
    # y = (x-xroot)*slope
    # p = (y-y.min())/(y.max()-y.min())
    return(p)

def get_marker_score(df, features, models):
    """
    Compute P(marker = +) for all markers of interest across all cells according to computed models 
    """
    score = np.stack([_marker_score_fun(df[m].values, models[m]) for m in features],axis=1)
    return(pd.DataFrame(score, index=df.index, columns=features))

def _harmonic_mean(a):
    N = a.size
    D = np.nansum((1/a))
    return( N/D)

def _marker2celltype_score(cell_score, cell_profile, agg='min'):
    """
    Given a ruleset for cell profiles (1 for expressed markers, -1 for not expressed, 0 for ignored) and a set of marker scores, returns the aggregated probability for the cell to derive from selected profile

    Input:
        cell_score: pd.DataFrame specifying _marker_score_fun values for each marker in a cell. *columns* must be marker names
        cell_profile: pd.Series specifying current cell type profile ruleset. *index* must be marker names

    Output:
        *scalar* corresponding to the aggregated score
    """
        
    idx = np.nonzero(cell_profile)
    s = np.where(cell_profile[idx] < 0, 1-cell_score[idx], cell_score[idx])
    return( np.asarray((s.min(),_harmonic_mean(s))) )

def _get_ct_score_main(X, table):
    X = X.loc[:,table.columns].copy() #ensure same column ordering
    
    score = np.stack(
        [np.apply_along_axis(_marker2celltype_score, 1, X, v[1].values) for v in table.iterrows()]
        ,axis=1
    )
    return(score)


def get_ct_score(mk_score, children, g):
    from scipy.stats import hmean
    
    ct_score = {}
    
    for ct in children:
        e = mk_score[g.nodes[ct]['expressed']]
        ne = 1-mk_score[g.nodes[ct]['not_expressed']]

        ct_profile = pd.concat((e,ne), axis=1)

        ct_score[ct] = pd.DataFrame({'min':ct_profile.min(axis=1), 'mean':hmean(ct_profile, axis=1, nan_policy='omit')})

    return(pd.concat(ct_score, axis=1))


def get_ct_index(min_score, avg_score, minscore_threshold=0.3, avgscore_threhsold=0.5, encoder=None):

    m = min_score.max(axis=1).values
    midx = np.argmax(min_score, axis=1)
    cidx = np.arange(min_score.shape[0]) 
    a_score = avg_score.values[cidx, midx]

    unknown_idx = encoder.transform(['unknown'])[0]

    ct = encoder.transform(min_score.idxmax(axis=1).values)
    ct = np.where(m>minscore_threshold, ct, np.nan)
    ct = np.where(np.isnan(ct)&(a_score<avgscore_threhsold), unknown_idx, ct)
    
    return(ct)


def get_landmark(df, ct_score, mst, ast, fbt, max_n,min_n):

    m = ct_score.xs('min', axis=1,level=1).max(axis=1) # min confidence per celltype
    m_idx = ct_score.xs('min', axis=1,level=1).values.argmax(axis=1) 
    a = ct_score.xs('mean', axis=1,level=1).values[np.arange(ct_score.shape[0]), m_idx] # average confidence per celltype

    m_ct = ct_score.xs('min', axis=1,level=1).idxmax(axis=1) # softmax celltype
    m_ct[(m<mst) & (a<ast)] = 'unknown' # choose events for unknown class
    m_ct[(m<mst) & (a>ast)] = pd.NA # ignore uncertain events

    gby = df.groupby(m_ct.values,observed=False, dropna=True)

    train_events = []
    train_labels = []

    for c in ct_score.columns.get_level_values(0).astype('category').categories.to_list()+['unknown']:

        if c not in gby.groups:
            events_idx = (m_ct.eq(c) & (m>fbt)).loc[lambda s: s].index # fallback events ###ct_score.xs('min',axis=1,level=1)[c].loc[lambda s: s > fbt].index 
        else:
            events_idx = gby.groups[c]
    
        
        if events_idx.size > max_n:
            n_nodes = int(np.floor(np.sqrt(max_n)))
            cluster_obj = SOMmelier(n_nodes, n_nodes)
            partitions = cluster_obj.cluster(df.iloc[events_idx,:].values)[0]
            events = df.loc[events_idx,:].groupby(partitions).mean()
        elif events_idx.size < min_n:
            events_idx = (m_ct.eq(c) & (m>fbt)).loc[lambda s: s].index # fallback events
            events = df.loc[events_idx,:]
        else:
            events = df.loc[events_idx,:]
    
        train_events.append(events)
        train_labels.extend([c]*events.shape[0])

    return((pd.concat(train_events),np.array(train_labels)))

def _create_network(markerfile):
    
    # Initialize directed graph
    g = nx.DiGraph()

    # Populate it based on markerfile
    g.add_nodes_from(markerfile.keys())
    nx.set_node_attributes(g, markerfile)
    g.add_edges_from(map(lambda x: (x[1]['parent'], x[0]), markerfile.items()))
    
    return(g)


def train_node(landmark_X, landmark_y):
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import LabelEncoder,MinMaxScaler
    from sklearn.linear_model import SGDClassifier
    # from xgboost import XGBClassifier

    scaler = MinMaxScaler().fit(landmark_X)
    X = scaler.transform(landmark_X)
    
    encoder = LabelEncoder().fit(landmark_y)
    y = encoder.transform(landmark_y)

    GS = GridSearchCV(SGDClassifier(loss='log_loss', penalty='elasticnet', max_iter=1000, early_stopping=True, validation_fraction=.1, class_weight='balanced'), 
                      param_grid={'alpha':[0.0001,0.001,0.01, 0.1, 1, 10], 'l1_ratio':[0,1, 0.25, 0.5, 0.75, 1]}, #
                      scoring = 'balanced_accuracy')
    model = GS.fit(X, y).best_estimator_
    # model = XGBClassifier(max_depth=10, tree_method='exact').fit(landmark_X,y)
    return(model, encoder, scaler)


def backgate(df, annotation, marker_pair, celltype=None, **kwargs):

    """
    df is a dataframe of events x markers
    annotation is an iterable of celltype annotations (of length n_events)
    marker_pairs is a tuple specifying marker pair to plot
    celltype instructs whethe to plot all celltypes at once (the default) or a specific celltype
    **kwargs are passed to internal call to ax.scatter
    """

    x_lab,y_lab = marker_pair
    
    df = df[[x_lab,y_lab]].copy()
    
    gby = df.groupby(annotation)
    
    
    celltype = set(annotation) if celltype is None else celltype if isinstance(celltype, list) else [celltype]
    
    fig, ax = plt.subplots()

    for ct in celltype:

        group = gby.get_group(ct)

        ax.scatter(group[x_lab], group[y_lab], s=.1, label=ct, **kwargs)
        ax.set_xlabel(x_lab)
        ax.set_ylabel(y_lab)
        
    fig.legend(markerscale=25, bbox_to_anchor=(1,0,.1,1), loc=10)
    fig.show()
    return(None)


def train_classifier(df, markerfile, mst=0.95, fbt=0.75, ast=.2, n_components=3, expr_threshold=None, grouper=None, sample=None, max_n=100, min_n =10, seed=1612):
    from collections import Counter
    import networkx as nx
    
    reduction_features = list(set([f for node in markerfile for x in ('expressed','not_expressed') for f in markerfile[node][x]]))
    
    df = df.reset_index(drop=True).loc[:,reduction_features].copy()
    predicted_classes = pd.DataFrame(index=df.index)
    
    print('Building graph..')
    models = nx.DiGraph(data=df.copy(), markerfile=markerfile, params = dict(mst=mst,fbt=fbt,ast=ast))    
    
    # Iterate recursively through the graph nodes
    g = _create_network(markerfile)
    
    for node, children in nx.bfs_successors(g, 'root'):
        
        print(f"Training Node: {node}")
        parent = next(g.predecessors(node), None)
        train_X = df.copy() if node == 'root' else df.loc[predicted_classes[parent].eq(node),:].reset_index(drop=True).copy()
        
        # Fit marker model
        node_features = list(set([f for node in children for x in ('expressed','not_expressed') for f in g.nodes(data=x)[node]]))
        mk_model = compute_marker_model(train_X, node_features, n_components=n_components, threshold=expr_threshold, grouper=grouper, sample=sample, random_state=seed)

        # Score nodes for marker expression
        mk_score = get_marker_score(train_X, node_features, mk_model)

        # Score celltype 
        ct_score = get_ct_score(mk_score, children, g)
        
        # Identify landmark nodes [further smoothing?]
        landmark_X, landmark_ct = get_landmark(train_X, ct_score, mst=mst, ast=ast,fbt=fbt,max_n=max_n,min_n=min_n)
        print(f"Selected \n{dict(Counter(landmark_ct))} for training")
        
        # Train model on landmarks
        M,encoder,scaler = train_node(landmark_X, landmark_ct)
        models.add_node(
            node, 
            model=M,
            encoder = encoder,
            scaler = scaler
        )
        if parent is not None:
            models.add_edge(parent, node)
        
        # Predict classes
        train_y = encoder.inverse_transform(M.predict(scaler.transform(train_X)))
        predicted_classes[node] = pd.Series(train_y, index=train_X.index)


    return(models)


def run_classification(df, models, ):

    df = df.copy()
    predicted_classes=pd.DataFrame(index=df.index)

    for node in models:

        parent = next(models.predecessors(node), None)

        M = models.nodes(data='model')[node]
        encoder = models.nodes(data='encoder')[node]
        scaler = models.nodes(data='scaler')[node]
        
        node_idx = df.index if parent is None else predicted_classes[parent].eq(node).loc[lambda s: s].index
        X = df.loc[node_idx,scaler.feature_names_in_]
        X = scaler.transform(X)

        y = M.predict(X)
        y = encoder.inverse_transform(y)
        
        predicted_classes[node] = pd.Series(y, index=node_idx)

    return(predicted_classes)
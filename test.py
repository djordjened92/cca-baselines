import os
import argparse
import yaml
import pickle

import numpy as np
from baselines import (
    ground_points,
    num_clusters,
    kmeans,
    dbscan,
    build_radius_graph,
    connected_components,
    clique_cover,
    metrics
)

def predict(method, points, labels, cam_ids, config):
    if method in ['kmeans', 'kmeans++']:
        n_clusters = num_clusters(cam_ids, labels, config['KMEANS']['N_CLUSTERS'])
        return kmeans(points,
                      n_clusters,
                      init='random' if method == 'kmeans' else 'k-means++',
                      n_init=config['KMEANS']['N_INIT'],
                      seed=config['KMEANS']['SEED'])
    if method == 'dbscan':
        return dbscan(points,
                      eps=config['DBSCAN']['EPS'],
                      min_samples=config['DBSCAN']['MIN_SAMPLES'])
    if method == 'graph_cc':
        g = build_radius_graph(points,
                               cam_ids,
                               config['GRAPH_CC']['RADIUS'],
                               config['GRAPH_CC']['CROSS_CAMERA_ONLY'])
        return connected_components(g)
    if method == 'clique_cover':
        g = build_radius_graph(points,
                               cam_ids,
                               config['CLIQUE_COVER']['RADIUS'],
                               config['CLIQUE_COVER']['CROSS_CAMERA_ONLY'])
        return clique_cover(g,
                            config['CLIQUE_COVER']['STRATEGY'],
                            config['CLIQUE_COVER']['INTERCHANGE'])
    raise ValueError(f'Unknown method: {method}')

def evaluate(ds, coo2meter, method, config):
    rand_index = []
    ami = []
    homogeneity = []
    completeness = []
    v_measure = []

    for scene in ds:
        labels = scene['node_labels']
        points = ground_points(scene['xws'], scene['yws'], coo2meter)
        predictions = predict(method, points, labels, scene['cam_ids'], config)

        rand_index.append(metrics.ari(labels, predictions))
        ami.append(metrics.ami(labels, predictions))
        homogeneity.append(metrics.homg_score(labels, predictions))
        completeness.append(metrics.cmplts_score(labels, predictions))
        v_measure.append(metrics.v_mesure(labels, predictions))

    return {
        'ARI': np.mean(rand_index),
        'AMI': np.mean(ami),
        'H': np.mean(homogeneity),
        'C': np.mean(completeness),
        'V-m': np.mean(v_measure),
    }

def main(config):
    for ds_name in config['DATASETS']:
        data_path = os.path.join(config['DATA_ROOT'], ds_name + '_crops.pkl')
        coo2meter = config['MAX_DIST'][ds_name]
        with open(data_path, "rb") as f:
            ds = pickle.load(f)

        print(f'\n{ds_name} ({len(ds)} scenes)')
        print(f'{"method":<14}' + ''.join(f'{k:>8}' for k in ['ARI', 'AMI', 'H', 'C', 'V-m']))
        for method in config['METHODS']:
            res = evaluate(ds, coo2meter, method, config)
            print(f'{method:<14}' + ''.join(f'{v:>8.4f}' for v in res.values()))

if __name__== '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default='config/config.yaml')
    args = parser.parse_args()

    config = yaml.safe_load(open(args.config, 'r'))
    main(config)

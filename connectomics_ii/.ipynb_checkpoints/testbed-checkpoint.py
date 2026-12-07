#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 14:05:16 2026

@author: wormulon
"""

print("A")
import navis,os,sys
import os,random,scipy,copy
import pandas as pd
import networkx as nx
from networkx.algorithms import community
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.io as pio
from neuprint import Client, NeuronCriteria as NC, fetch_neurons
sys.path.append(os.getcwd()+'/code')
from connectomics_functions import *
from riar_synapse_clustering import cluster_riar_synapses
print("B")

####################################################################
# Loading C. elegans connectome
####################################################################
edge_list_path = "data/NeuronConnect.csv"
raw_data1 = pd.read_csv(edge_list_path)
raw_data1 = raw_data1.rename(columns={'Nbr': 'weight'})
raw_data1 = raw_data1.drop(np.where(raw_data1.Type == "NMJ")[0])

G_dir_elegans = nx.from_pandas_edgelist(
    raw_data1,
    source='Neuron 1',
    target='Neuron 2',
    edge_attr='weight',
    create_using=nx.DiGraph()
)


####################################################################
# Loading Drosophila ADULT connectome
####################################################################
edge_list_path = "connections_princeton.csv"
raw_data = pd.read_csv(edge_list_path)
raw_data = raw_data.rename(columns={'syn_count': 'weight'})


G_dir_dros = nx.from_pandas_edgelist(
    raw_data,
    source='pre_root_id',
    target='post_root_id',
    edge_attr='weight',
    create_using=nx.DiGraph()
)


####################################################################
# Loading Drosophila ADULT connectome, thresholded at 5 synapses
####################################################################
raw_data3 = raw_data[raw_data["weight"] >= 5]
G_dir_dros_thresh = nx.from_pandas_edgelist(
    raw_data3,
    source='pre_root_id',
    target='post_root_id',
    edge_attr='weight',
    create_using=nx.DiGraph()
)

# Let us see what is on the menue: 
print("-------------------------------------------------------")
print("These are the neuropil modules annotated in the data:")
print(np.unique(raw_data["neuropil"]))





#Detecting communities DROSOPHILA
communities = nx.community.louvain_communities(
    G_dir_dros_thresh,
    weight="weight",  # use edge weights; set None for unweighted
    resolution=1.0,
    seed=42
)

# Convert communities to node -> module ID
module_annotation = {
    node: module_id
    for module_id, community in enumerate(communities)
    for node in community
}

# Store annotation directly in the graph
nx.set_node_attributes(G_dir_dros_thresh, module_annotation, "module")

print(f"Detected {len(communities)} modules")




#Detecting communities ELEGANS 
communities = nx.community.louvain_communities(
    G_dir_elegans,
    weight="weight",  # use edge weights; set None for unweighted
    resolution=1.0,
    seed=42
)

# Convert communities to node -> module ID
module_annotation_elegans = {
    node: module_id
    for module_id, community in enumerate(communities)
    for node in community
}

# Store annotation directly in the graph
nx.set_node_attributes(G_dir_elegans, module_annotation_elegans, "module")

print(f"Detected {len(communities)} modules")






#Defining the olfactory neruons as starting points for the random walk
olfactory_celegans = ["AWAR","AWAL","AWBR","AWBL","AWCR","AWCL",]
olfactory_drosophila = [
    # Insert your actual olfactory neuron IDs here
    720575940628677114,
    720575940622360358,
    720575940642599328,
    720575940621654298,
    720575940627000582,
    720575940628953210,
]


# =============================================================================
#  Random walking drosophila and C.elegans
# =============================================================================


G_dros_random = nx.gnm_random_graph(
    n=G_dir_dros_thresh.number_of_nodes(),
    m=G_dir_dros_thresh.number_of_edges(),
    directed=True,
    seed=42
)

# Map random graph nodes to original neuron IDs
node_mapping = dict(enumerate(G_dir_dros_thresh.nodes()))

G_dros_random = nx.relabel_nodes(
    G_dros_random,
    node_mapping
)


# Map random graph nodes to original neuron IDs
node_mapping = dict(enumerate(G_dir_dros_thresh.nodes()))

G_dros_random = nx.relabel_nodes(
    G_dros_random,
    node_mapping
)
nx.set_node_attributes(G_dros_random, module_annotation, "module")

olfactory_celegans = ["AWAR","AWAL","AWBR","AWBL","AWCR","AWCL",]

olfactory_drosophila = [
    # Insert your actual olfactory neuron IDs here
    720575940628677114,
    720575940622360358,
    720575940642599328,
    720575940621654298,
    720575940627000582,
    720575940628953210,
]

# --------------------------------------------------
# Run propagation simulations
# --------------------------------------------------

n_walks = 100
max_steps = 80

# C. elegans
print('Random walking through Drosophila connectome')
mean_drosophila, std_drosophila, pct_drosophila,mdl_drosophila = random_walk_propagation(
        G_dir_dros_thresh,
        olfactory_drosophila,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        weight_erosion=None,
        seed=42,
        n_jobs=16
    )

mean_elegans, std_elegans, pct_elegans,mdl_elegans = random_walk_propagation(
        G_dir_elegans,
        olfactory_celegans,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        weight_erosion=None,
        seed=42,
        n_jobs=16
    )

mean_random, std_random, pct_random,mdl_random = random_walk_propagation(
        G_dros_random,
        olfactory_drosophila,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        weight_erosion=None,
        seed=42,
        n_jobs=16
    )




# --------------------------------------------------
# Plot propagation comparison
# --------------------------------------------------

steps = np.arange(max_steps + 1)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# --------------------------------
# Plot 1: Number of neurons visited
# --------------------------------

axes[0].plot(
    steps,
    mean_drosophila,
    label="Drosophila"
)
axes[0].fill_between(
    steps,
    mean_drosophila - std_drosophila,
    mean_drosophila + std_drosophila,
    alpha=0.2
)


axes[0].plot(
    steps,
    mean_elegans,
    label="C.elegans"
)
axes[0].fill_between(
    steps,
    mean_elegans - std_elegans,
    mean_elegans + std_elegans,
    alpha=0.2
)




axes[0].plot(
    steps,
    mean_random,
    label="Drosophila random"
)
axes[0].fill_between(
    steps,
    mean_random - std_random,
    mean_random + std_random,
    alpha=0.2
)

axes[0].set_xlabel("Random walk steps")
axes[0].set_ylabel("Average unique neurons visited")
axes[0].set_title("Neuronal propagation")
axes[0].legend()


# --------------------------------
# Plot 2: Percentage of nervous system visited
# --------------------------------



axes[1].plot(
    steps,
    pct_drosophila,
    label="Drosophila"
)

axes[1].plot(
    steps,
    pct_elegans,
    label="C. elegans"
)

axes[1].plot(
    steps,
    pct_random,
    label="Drosophila random"
)


axes[1].set_xlabel("Random walk steps")
axes[1].set_ylabel("Neurons visited (% of network)")
axes[1].set_title("Relative propagation")
axes[1].legend()


# --------------------------------
# Plot 2: Percentage of nervous system visited
# --------------------------------



axes[2].plot(
    steps,
    mdl_drosophila,
    label="Drosophila"
)

axes[2].plot(
    steps,
    mdl_elegans,
    label="C. elegans"
)


axes[2].plot(
    steps,
    mdl_random,
    label="Drosophila random"
)


axes[2].set_xlabel("Random walk steps")
axes[2].set_ylabel("Modules visited (% of network)")
axes[2].set_title("Relative propagation")
axes[2].legend()








# =============================================================================
#  Random walking drosophila and erroded networks... 
# =============================================================================


# --------------------------------------------------
# Run propagation simulations
# --------------------------------------------------

n_walks = 100
max_steps = 80



# Drosophila
print('Random walking through Drosophila connectome')
mean_drosophila, std_drosophila, pct_drosophila,mdl_drosophila = (
    random_walk_propagation(
        G_dir_dros_thresh,
        olfactory_drosophila,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        seed=42
    )
)

print('Random walking through Drosophila connectome')
mean_dros90, std_dros90, pct_dros90,mdl_dros90 = random_walk_propagation(
        G_dir_dros_thresh,
        olfactory_drosophila,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        weight_erosion={
            "percentage": 0.1,
            "weight_cutoff": 2.0
        },
        seed=42,
        n_jobs=16
    )


print('Random walking through Drosophila connectome')
mean_dros80, std_dros80, pct_dros80, mdl_dros80 = random_walk_propagation(
        G_dir_dros_thresh,
        olfactory_drosophila,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        weight_erosion={
            "percentage": 0.2,
            "weight_cutoff": 2.0
        },
        seed=42,
        n_jobs=16
    )
print('Random walking through Drosophila connectome')
mean_dros50, std_dros50, pct_dros50,mdl_dros50 = random_walk_propagation(
        G_dir_dros_thresh,
        olfactory_drosophila,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        weight_erosion={
            "percentage": 0.5,
            "weight_cutoff": 2.0
        },
        seed=42,
        n_jobs=16
    )

print('Random walking through Drosophila connectome')
mean_dros30, std_dros30, pct_dros30,mdl_dros30 = random_walk_propagation(
        G_dir_dros_thresh,
        olfactory_drosophila,
        n_walks=n_walks,
        max_steps=max_steps,
        weighted=True,
        weight_erosion={
            "percentage": 0.7,
            "weight_cutoff": 2.0
        },
        seed=42,
        n_jobs=16
    )



# --------------------------------------------------
# Plot propagation comparison
# --------------------------------------------------

steps = np.arange(max_steps + 1)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# --------------------------------
# Plot 1: Number of neurons visited
# --------------------------------

axes[0].plot(
    steps,
    mean_drosophila,
    label="Drosophila"
)
axes[0].fill_between(
    steps,
    mean_drosophila - std_drosophila,
    mean_drosophila + std_drosophila,
    alpha=0.2
)


axes[0].plot(
    steps,
    mean_dros90,
    label="Drosophila 80 %"
)
axes[0].fill_between(
    steps,
    mean_dros90 - std_dros90,
    mean_dros90 + std_dros90,
    alpha=0.2
)



axes[0].plot(
    steps,
    mean_dros80,
    label="Drosophila 80 %"
)
axes[0].fill_between(
    steps,
    mean_dros80 - std_dros80,
    mean_dros80 + std_dros80,
    alpha=0.2
)

axes[0].plot(
    steps,
    mean_dros50,
    label="Drosophila 50 %"
)
axes[0].fill_between(
    steps,
    mean_dros50 - std_dros50,
    mean_dros50 + std_dros50,
    alpha=0.2
)

axes[0].plot(
    steps,
    mean_dros30,
    label="Drosophila 80 %"
)
axes[0].fill_between(
    steps,
    mean_dros30 - std_dros30,
    mean_dros30 + std_dros30,
    alpha=0.2
)





axes[0].set_xlabel("Random walk steps")
axes[0].set_ylabel("Average unique neurons visited")
axes[0].set_title("Neuronal propagation")
axes[0].legend()


# --------------------------------
# Plot 2: Percentage of nervous system visited
# --------------------------------



axes[1].plot(
    steps,
    pct_drosophila,
    label="Drosophila"
)

axes[1].plot(
    steps,
    pct_dros90,
    label="Drosophila 90%"
)

axes[1].plot(
    steps,
    pct_dros80,
    label="Drosophila 80%"
)



axes[1].plot(
    steps,
    pct_dros50,
    label="Drosophila 50%"
)

axes[1].plot(
    steps,
    pct_dros30,
    label="Drosophila 30%"
)        

axes[1].set_xlabel("Random walk steps")
axes[1].set_ylabel("Neurons visited (% of network)")
axes[1].set_title("Relative propagation")
axes[1].legend()


# --------------------------------
# Plot 2: Percentage of nervous system visited
# --------------------------------



axes[2].plot(
    steps,
    mdl_drosophila,
    label="Drosophila"
)

axes[2].plot(
    steps,
    mdl_dros90,
    label="Drosophila 90%"
)


axes[2].plot(
    steps,
    mdl_dros80,
    label="Drosophila 80%"
)



axes[2].plot(
    steps,
    mdl_dros50,
    label="Drosophila 30%"
) 


axes[2].plot(
    steps,
    mdl_dros30,
    label="Drosophila 50%"
) 
     

axes[2].set_xlabel("Random walk steps")
axes[2].set_ylabel("Modules visited (% of network)")
axes[2].set_title("Relative propagation")
axes[2].legend()

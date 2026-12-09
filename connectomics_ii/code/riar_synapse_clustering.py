"""Extract and cluster RIAR synapses from Ruach et al. Dataset S1.

The MAT file contains the N2U reconstruction used to calculate contour
distances. This is a different coordinate system/reconstruction from the
small NeuroMorpho RIAR.swc file in this directory, so the two must not
be overlaid without an explicit registration transform.
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matio
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


HERE = Path(__file__).resolve().parent
MAT_PATH = HERE.parent / "data" / "Supplementary_File1all_neurons.mat"


def load_mat_file(path):
    """Load MATLAB tables as DataFrames as well as ordinary MAT arrays."""
    return matio.load_from_mat(path, variable_names=["all_neurons"])


def get_field(obj, field):
    """Retrieve a field from a MATLAB struct or Python dictionary."""
    if isinstance(obj, dict):
        return obj[field]

    if isinstance(obj, np.void) and field in (obj.dtype.names or ()):
        return obj[field]

    if hasattr(obj, field):
        return getattr(obj, field)

    raise KeyError(f"Field '{field}' not found in MATLAB structure.")


def as_dataframe(data):
    """Convert MATLAB-loaded data into a pandas DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data.copy()

    if isinstance(data, dict):
        return pd.DataFrame(data)

    if isinstance(data, np.ndarray) and data.dtype.names is not None:
        return pd.DataFrame.from_records(data)

    raise TypeError(
        "Cannot convert MATLAB data to a DataFrame. "
        f"Received object of type {type(data)}."
    )


def silhouette_precomputed(distances, labels):
    """Mean silhouette coefficient for a precomputed distance matrix."""
    values = []

    for i, label in enumerate(labels):
        same = labels == label
        same[i] = False

        if not same.any():
            values.append(0.0)
            continue

        within = distances[i, same].mean()

        nearest_other = min(
            distances[i, labels == other].mean()
            for other in np.unique(labels)
            if other != label
        )

        values.append(
            (nearest_other - within) / max(within, nearest_other)
        )

    return float(np.mean(values))


def text_values(values):
    """Combine unique, non-null values into a semicolon-separated string."""
    return ";".join(
        sorted({str(v) for v in values if pd.notna(v)})
    )


def cluster_riar_synapses(n_clusters, mat_path=MAT_PATH, output_dir=None):
    """Cluster RIAR synaptic sites by contour distance.

    Parameters
    ----------
    n_clusters : int
        Number of hierarchical clusters to form (at least 2).
    mat_path : path-like, optional
        Ruach et al. Dataset S1 MAT file.
    output_dir : path-like or None, optional
        Directory in which CSV and PNG results are written. If None,
        no files are written.

    Returns
    -------
    sites : pandas.DataFrame
        One row per unique registered RIAR synaptic site, including its cluster.
    summary : pandas.DataFrame
        Site count and mean position for each cluster.
    silhouette : float
        Silhouette score calculated from the contour-distance matrix.
    """

    if isinstance(n_clusters, bool) or not isinstance(
        n_clusters, (int, np.integer)
    ):
        raise TypeError("n_clusters must be an integer")

    # Load the MAT file, including its MATLAB table objects.
    mat_data = load_mat_file(Path(mat_path))

    neurons = np.asarray(mat_data["all_neurons"]).ravel()

    names = [
        str(np.asarray(get_field(neuron, "NameStr")).item())
        for neuron in neurons
    ]

    if "RIAR" not in names:
        raise ValueError("RIAR was not found in the MAT file.")

    riar = neurons[names.index("RIAR")]

    # Extract synaptic contacts and registered synaptic positions
    contacts = as_dataframe(
        get_field(riar, "all_synapses")
    ).reset_index(drop=True)

    registered = as_dataframe(
        get_field(riar, "synapsesObjs")
    ).reset_index(drop=True)

    contacts[["riar_x", "riar_y", "riar_z"]] = (
        registered[["x1", "y1", "z1"]].to_numpy()
    )

    contacts["synapse_id"] = contacts["idx"].astype(int)
    contacts["site_id"] = contacts["adjMatInd"].astype(int)

    contacts = contacts.rename(
        columns={
            "x": "density_x",
            "y": "density_y",
            "z": "density_z",
        }
    )

    # Group partner-specific copies of polyadic synapses
    # by their registered position on RIAR.
    groups = contacts.groupby("site_id", sort=False)

    sites = groups.first().reset_index()

    sites["synapse_ids"] = (
        groups["synapse_id"].apply(text_values).to_numpy()
    )

    sites["directions"] = (
        groups["dierection"].apply(text_values).to_numpy()
    )

    sites["presynaptic_neurons"] = (
        groups["pre"].apply(text_values).to_numpy()
    )

    sites["postsynaptic_neurons"] = (
        groups["post"].apply(text_values).to_numpy()
    )

    # Extract the contour-distance matrix.
    # Use the first occurrence of each unique registered site.
    first_rows = np.flatnonzero(
        ~contacts["site_id"].duplicated()
    )

    contour = np.asarray(
        get_field(riar, "dist_map"),
        dtype=float
    )[np.ix_(first_rows, first_rows)]

    if (
        not np.allclose(contour, contour.T)
        or not np.allclose(np.diag(contour), 0)
    ):
        raise ValueError(
            "RIAR contour-distance matrix is not a valid symmetric matrix."
        )

    if not 2 <= n_clusters < len(sites):
        raise ValueError(
            f"n_clusters must be between 2 and {len(sites) - 1}"
        )

    # Hierarchical clustering using average linkage
    tree = linkage(
        squareform(contour, checks=False),
        method="average"
    )

    sites["cluster"] = fcluster(
        tree,
        n_clusters,
        criterion="maxclust"
    )

    score = silhouette_precomputed(
        contour,
        sites["cluster"].to_numpy()
    )

    # Summarise the clusters
    summary = (
        sites.groupby("cluster")
        .agg(
            n_sites=("site_id", "size"),
            mean_x=("riar_x", "mean"),
            mean_y=("riar_y", "mean"),
            mean_z=("riar_z", "mean"),
        )
        .reset_index()
    )

    summary["selected_k"] = n_clusters
    summary["silhouette"] = score

    # Plot RIAR morphology and clustered synaptic sites
    rows = as_dataframe(get_field(riar, "rows"))

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")

    for row in rows.itertuples(index=False):
        ax.plot(
            [row.x1, row.x2],
            [row.y1, row.y2],
            [row.z1, row.z2],
            color="0.75",
            lw=0.7,
        )

    scatter = ax.scatter(
        sites["riar_x"],
        sites["riar_y"],
        sites["riar_z"],
        c=sites["cluster"],
        cmap="tab10",
        s=24,
        depthshade=False,
    )

    ax.set(
        xlabel="x (µm)",
        ylabel="y (µm)",
        zlabel="z (µm)",
    )

    ax.set_title(
        f"RIAR synaptic sites: contour-distance clustering (k={n_clusters})"
    )

    ax.legend(
        *scatter.legend_elements(),
        title="Cluster",
        loc="upper left",
    )

    fig.tight_layout()

    # Save results if an output directory was specified
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        contacts.to_csv(
            output_dir / "RIAR_synapse_contacts.csv",
            index=False,
        )

        sites.to_csv(
            output_dir / "RIAR_synaptic_sites_clustered.csv",
            index=False,
        )

        summary.to_csv(
            output_dir / "RIAR_cluster_summary.csv",
            index=False,
        )

        fig.savefig(
            output_dir / "RIAR_synaptic_clusters.png",
            dpi=180,
        )

    plt.close(fig)

    print(
        f"RIAR: {len(contacts)} contact rows, "
        f"{len(sites)} unique registered sites"
    )

    print(
        f"Selected {n_clusters} clusters; "
        f"silhouette={score:.3f}"
    )

    print(summary.to_string(index=False))

    return sites, summary, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "-k",
        "--n-clusters",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    cluster_riar_synapses(
        args.n_clusters,
        output_dir=HERE / "data",
    )


if __name__ == "__main__":
    main()

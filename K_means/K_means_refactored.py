import sys
import socket
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from mpl_toolkits.mplot3d import Axes3D

warnings.filterwarnings("ignore")


# -----------------------------
# Socket-Kommunikation & ProB
# -----------------------------

def read_line(sock):
    """Empfängt eine Zeile (bis '\n') vom Socket."""
    result = []
    while True:
        data = sock.recv(1).decode("utf-8")
        if data == "\n":
            break
        result.append(data)
    return "".join(result)


def log_response(sock):
    """Schreibt die Antwort von ProB in log.txt."""
    response = read_line(sock)
    with open("log.txt", "a", encoding="utf-8") as f:
        f.write("response: " + response + "\n")


def initialize(sock, b_points, b_centroid_map, k, point_map, color_map):
    """Initialisiert die B-Maschine in ProB."""
    color_map_b = "{" + ", ".join(f"{cid} |-> \"{c}\"" for cid, c in color_map.items()) + "}"
    predicate = (
        f"NUMBER_CENTROIDS = {k} & "
        f"POINTS = {b_points} & "
        f"CLUSTERS = 1..{k} & "
        f"CENTROID_MAP = {b_centroid_map} & "
        f"POINT_MAP = {point_map} & "
        f"CLUSTER_ALLOCATION = {{}} & "
        f"CLUSTER_COLOR_MAP = {color_map_b}"
    )

    # setup_constants
    read_line(sock)  # Anfrage von ProB
    sock.sendall(json.dumps({
        "op": "$setup_constants", "delta": 0,
        "predicate": "1=1", "done": "false"
    }).encode("utf-8") + b"\n")

    # initialise_machine
    read_line(sock)  # nächste Anfrage
    sock.sendall(json.dumps({
        "op": "$initialise_machine", "delta": 0,
        "predicate": predicate, "done": "false"
    }).encode("utf-8") + b"\n")


def assign_points(sock):
    """Führt die Operation assign_points_to_clusters aus."""
    req = json.loads(read_line(sock))
    if int(req["finished"]) == 1:
        return True

    if "final" in req["enabledOperations"].split(","):
        sock.sendall(json.dumps({
            "op": "final", "delta": 1000,
            "predicate": "1=1", "done": "true"
        }).encode("utf-8") + b"\n")
        return True

    sock.sendall(json.dumps({
        "op": "assign_points_to_clusters", "delta": 1000,
        "predicate": "1=1", "done": "false"
    }).encode("utf-8") + b"\n")
    return False


def compute_centroids(sock):
    """Führt die Operation compute_new_centroids aus."""
    req = json.loads(read_line(sock))
    if int(req["finished"]) == 1:
        return True

    if "final" in req["enabledOperations"].split(","):
        sock.sendall(json.dumps({
            "op": "final", "delta": 1000,
            "predicate": "1=1", "done": "true"
        }).encode("utf-8") + b"\n")
        return True

    sock.sendall(json.dumps({
        "op": "compute_new_centroids", "delta": 1000,
        "predicate": "1=1", "done": "false"
    }).encode("utf-8") + b"\n")
    return False


# -----------------------------
# VisB-Output
# -----------------------------

def generate_point_map_b_format(points):
    """Erstellt B-Format für POINT_MAP."""
    entries = [f"{i + 1} |-> ({x} |-> {y})" for i, (x, y) in enumerate(points)]
    return "{" + ", ".join(entries) + "}"


def generate_svg(radius, stroke, x_min, y_min, x_max, y_max, k, n):
    """Erzeugt SVG mit Punkten und Clustern."""
    width, height = x_max - x_min, y_max - y_min
    pad = 6 * radius + 4 * stroke

    header = (
        '<svg xmlns="http://www.w3.org/2000/svg"\n'
        ' width="1000" height="1000"\n'
        f' viewBox="{x_min - 2 * pad} {y_min - 2 * pad} {width + 4 * pad} {height + 4 * pad}"\n'
        ' preserveAspectRatio="xMinYMin meet">\n'
    )
    footer = "</svg>\n"

    colors = ["blue", "red", "green", "orange", "purple",
              "brown", "cyan", "magenta", "lime", "gold"]

    elements = [
        f'<rect x="{x_min - pad}" y="{y_min - pad}" '
        f'width="{width + 2 * pad}" height="{height + 2 * pad}" '
        f'fill="none" stroke="pink" stroke-width="{stroke}"/>'
    ]

    # Punkte
    for i in range(1, n + 1):
        elements.append(
            f'<circle id="punkt{i}" cx="0" cy="0" r="{radius * 2}" '
            f'fill="black" stroke="black" stroke-width="{stroke}"/>'
        )

    # Cluster-Zentren
    color_map = {}
    for i in range(1, k + 1):
        color = colors[(i - 1) % len(colors)]
        color_map[i] = color
        elements.append(
            f'<text id="cluster{i}" x="0" y="0" font-size="{radius * 20}" '
            f'fill="black" text-anchor="middle" alignment-baseline="middle" font-weight="bold">+</text>'
        )

    with open("punkt.svg", "w") as f:
        f.write(header + "\n".join(elements) + footer)

    return color_map


def generate_points_json(k, n):
    """Erzeugt points.json für VisB."""
    items = []

    # Zentren
    for i in range(1, k + 1):
        items.append({"id": f"cluster{i}", "attr": "x", "value": f"prj1(CENTROID_MAP({i}))"})
        items.append({"id": f"cluster{i}", "attr": "y", "value": f"prj2(CENTROID_MAP({i}))"})

    # Punkte
    for i in range(1, n + 1):
        items.append({"id": f"punkt{i}", "attr": "cx", "value": f"prj1(POINT_MAP({i}))"})
        items.append({"id": f"punkt{i}", "attr": "cy", "value": f"prj2(POINT_MAP({i}))"})
        items.append({"id": f"punkt{i}", "attr": "fill", "value": f"CLUSTER_COLOR_MAP(CLUSTER_ALLOCATION({i}))"})

    with open("points.json", "w") as f:
        json.dump({"svg": "punkt.svg", "items": items}, f, indent=2)


# -----------------------------
# Plot Helper
# -----------------------------

def plot_kmeans(data, k, title, dim=2):
    """Plot mit KMeans (intern)."""
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(data)
    centroids = kmeans.cluster_centers_

    colors = ["red", "green", "blue", "purple", "orange", "cyan", "magenta", "yellow"]

    plt.figure(figsize=(10, 7))

    if dim == 2:
        for i in range(k):
            pts = data[labels == i]
            plt.scatter(pts[:, 0], pts[:, 1],
                        s=25, color=colors[i % len(colors)],
                        label=f"Cluster {i + 1}", alpha=0.9)

        plt.scatter(centroids[:, 0], centroids[:, 1],
                    s=100, c="black", marker="x", label="Centroids")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.gca().invert_yaxis()
        plt.grid(True)

    elif dim == 3:
        ax = plt.axes(projection="3d")
        for i in range(k):
            pts = data[labels == i]
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                       s=20, color=colors[i % len(colors)],
                       label=f"Cluster {i + 1}", alpha=0.6)

        ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
                   s=100, c="black", marker="x", label="Centroids")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def init_centroids_randomized(X, k, sigma_factor=0.5):
    # 1. Sort by sum of features (generalizes to any dimension)
    sort_key = X.sum(axis=1)
    sorted_idx = np.argsort(sort_key)
    X_sorted = X[sorted_idx]

    # 2. Split into k subsets
    subsets = np.array_split(X_sorted, k)
    centroids = []

    for subset in subsets:
        mu = subset.mean(axis=0)

        # use std deviation of subset as spread
        std = subset.std(axis=0)

        # smaller sigma to avoid large deviation
        sigma = std * sigma_factor

        # sample one centroid from normal distribution
        centroid = np.random.normal(mu, sigma)
        centroids.append(centroid)

    return np.array(centroids)
# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    # Beispiel-Datensätze laden
    iris = pd.read_csv("../data/iris.csv", sep=",")
    universe = pd.read_csv("../data/7_universe.csv", sep=",")
    montecarlo = pd.read_csv("../data/montecarlo_synth.csv", sep=",")

    montecarlo_noise = montecarlo[montecarlo["label"] == 0]
    montecarlo_c1 = montecarlo[montecarlo["label"] == 1]
    montecarlo_c2 = montecarlo[montecarlo["label"] == 2]
    montecarlo_c3 = montecarlo[montecarlo["label"] == 3]

    montecarlo_ordered = pd.concat(
        [montecarlo[montecarlo["label"] == 1],
         montecarlo[montecarlo["label"] == 2],
         montecarlo[montecarlo["label"] == 3],
         montecarlo[montecarlo["label"] == 0]]
    )
    import matplotlib.pyplot as plt

    # Clusterfarben festlegen
    color_map = {
        1: "red",
        2: "green",
        3: "blue",
        0: "gray"
    }

    plt.figure(figsize=(7, 6))

    for label, color in color_map.items():
        subset = montecarlo_ordered[montecarlo_ordered["label"] == label]
        plt.scatter(
            subset["x"], subset["y"],
            s=30, c=color, label=f"Cluster {label}" if label != 0 else "Noise",
            alpha=0.7, edgecolors="k"
        )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.gca().invert_yaxis()
    plt.title("Monte Carlo Ordered Dataset")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.show()



    # Beispiel: Universe nutzen
    X = montecarlo_ordered.to_numpy()[:, :2]
    z_title = "montecarlo"

    # Radius/Stroke für SVG berechnen
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    dists, _ = nn.kneighbors(X)
    radius = 0.33 * dists[:, 1].mean() / 2.0
    x_min, y_min = X.min(axis=0)
    x_max, y_max = X.max(axis=0)
    stroke = radius / 10.0

    k = 3
    color_map = generate_svg(radius, stroke, x_min, y_min, x_max, y_max, k, len(X))
    #plot_kmeans(X, k, z_title, dim=2)

    # ProB-Verbindung (optional)
    try:
        port = int(sys.argv[1])
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.connect(("127.0.0.1", port))

            while True:
                # Punkt- und Zentroiden-Maps
                b_points = "{" + ", ".join(f"({x} |-> {y})" for x, y in X) + "}"
                point_map = generate_point_map_b_format(X)
                generate_points_json(k, len(X))

                centroids = init_centroids_randomized(X, k)
                centroid_map = "{" + ", ".join(f"{i+1} |-> ({x} |-> {y})"
                                               for i, (x, y) in enumerate(centroids)) + "}"

                initialize(sock, b_points, centroid_map, k, point_map, color_map)

                finished = False
                while not finished:
                    finished = assign_points(sock)
                    finished = compute_centroids(sock)

    except Exception as e:
        print(f"Error: {e}")

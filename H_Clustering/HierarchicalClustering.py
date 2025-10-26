import os
import random

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
import numpy as np
import json
import socket
import sys


def intern_clustering(X_unique, name):
    Z = linkage(X_unique, method='single')

    # --- automatische Wahl des Thresholds per größtem Distanzsprung ---
    d = Z[:, 2]                      # Fusionsdistanzen (monoton steigend)
    if len(d) >= 2:
        gaps = np.diff(d)
        knee = np.argmax(gaps)       # Index des größten Sprungs
        t = 0.5 * (d[knee] + d[knee + 1])  # Schwelle zwischen den beiden
    else:
        t = d[0] if len(d) == 1 else 0.0   # Edge-Cases sehr kleiner Samples

    clusters = fcluster(Z, t=t, criterion='distance')
    # -------------------------------------------------------------------

    plt.figure(figsize=(10, 7))
    # Farbschema dynamisch je nach Anzahl Cluster
    ncl = np.unique(clusters).size
    cmap = plt.get_cmap('tab10', ncl)

    for idx, i in enumerate(np.unique(clusters)):
        cluster_points = X_unique[clusters == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                    s=30, color=cmap(idx), label=f'Cluster {i}', alpha=0.9)

    plt.title(name)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)
    plt.gca().invert_yaxis()  # Optional – falls du es wie bei ProB brauchst
    plt.tight_layout()
    plt.show()


def ComputeMinimalDistanceAndSwitchMode(client_socket):
    request = json.loads(read_line(client_socket))
    finished = (int(request['finished']) == 1)
    enabledOptions = request['enabledOperations'].split(',')
    if finished:
        return True
    if "final" in enabledOptions:
        response = json.dumps({
            'op': "final",
            'delta': 1000,
            'predicate': "1=1",
            'done': "true"
        }) + "\n"
        client_socket.sendall(response.encode('utf-8'))
        return True
    response = json.dumps({
        'op': "ComputeMinimalDistanceAndSwitchMode",
        'delta': 1000,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))
    return finished


def MergeClustersFromMinDist(client_socket):
    request = json.loads(read_line(client_socket))
    finished = (int(request['finished']) == 1)
    enabledOptions = request['enabledOperations'].split(',')
    if finished:
        return True
    if "final" in enabledOptions:
        response = json.dumps({
            'op': "final",
            'delta': 1000,
            'predicate': "1=1",
            'done': "true"
        }) + "\n"
        client_socket.sendall(response.encode('utf-8'))
        return True
    response = json.dumps({
        'op': "MergeClustersFromMinDist",
        'delta': 1000,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))
    return finished


def generate_svg_with_colored_circles(radius, stroke, x_min, y_min, x_max, y_max, n):
    width = x_max - x_min
    height = y_max - y_min
    pad = 6*radius + 4*stroke

    svg_header = (
        '<svg xmlns="http://www.w3.org/2000/svg"\n'
        '     width="1000" height="1000"\n'
        f'     viewBox="{x_min - 2 * pad} {y_min - 2 * pad} {width + 4 * pad} {height + 4 * pad}"\n'
        '     preserveAspectRatio="xMinYMin meet">\n'
    )
    svg_footer = '</svg>\n'

    colors = [
        "blue", "red", "green", "orange", "purple",
        "brown", "cyan", "magenta", "lime", "gold"
    ]

    color_map = {}
    elements = ""

    elements += (f'  <rect x="{x_min - pad}" y="{y_min - pad}" '
                 f'width="{width + 2 * pad}" height="{height + 2 * pad}" '
                 f'fill="none" stroke="pink" stroke-width="{stroke}"/>\n')

    # Kreise für die Punkte generieren
    # Punkte mit dynamischem Radius/Stroke
    for i in range(1, n + 1):
        elements += (f'  <circle id="point{i}" cx="0" cy="0" r="{radius}" '
                     f'fill="black" stroke="black" stroke-width="{stroke}"/>\n')

    # Farben für Cluster-Map (1..n zyklisch)
    for i in range(1, n + 1):
        color_map[i] = colors[(i - 1) % len(colors)]

    # Kreise für die punkte generieren
    svg_content = svg_header + elements + svg_footer

    path = os.path.join(os.getcwd(), "punkte_h.svg")
    with open(path, "w") as f:
        f.write(svg_content)

    return color_map


def generate_points_json_from_clusters_and_points(n):
    items = []

    # Datenpunkte (punkt1 .. punktN)
    for i in range(1, n + 1):
        items.append({
            "id": f"point{i}",
            "attr": "cx",
            "value": f"prj1(POINTS({i}))"
        })
        items.append({
            "id": f"point{i}",
            "attr": "cy",
            "value": f"prj2(POINTS({i}))"
        })
        items.append({
            "id": f"point{i}",
            "attr": "fill",
            "value": f"CLUSTER_COLOR_MAP(CLUSTER_VON_PUNKT({i}))"
        })

    visb_config = {
        "svg": "punkte_h.svg",
        "items": items
    }

    path = os.path.join(os.getcwd(), "points_h.json")
    with open(path, "w") as f:
        json.dump(visb_config, f, indent=2)


def generate_point_map_b_format(points):
    sorted_points = sort_points_for_color_distribution(points)
    entries = [f"{i + 1} |-> ({x} |-> {y})" for i, (x, y) in enumerate(sorted_points)]
    return "{" + ", ".join(entries) + "}", sorted_points  # Gib die sortierten Punkte zurück


def generate_clusters_b_format(num_points):
    entries = [f"{i + 1} |-> {{{i + 1}}}" for i in range(num_points)]
    return "{" + ", ".join(entries) + "}"


def generate_color_map_b_format(color_map):
    return "{" + ", ".join(f"{k} |-> \"{v}\"" for k, v in color_map.items()) + "}"


def read_line(sock):
    result = []
    while True:
        data = sock.recv(1).decode('utf-8')
        if data == '\n':
            break
        result.append(data)
    return ''.join(result)


def initialize(client_socket, point_map_b_format,
               color_map_b_format, clusters_b_format):
    predicate_str = (
        f"POINTS = {point_map_b_format} & "
        f"CLUSTER_COLOR_MAP = {color_map_b_format} & "
        f"CLUSTERS = {clusters_b_format}"
    )

    request = json.loads(read_line(client_socket))
    response = json.dumps({
        'op': '$setup_constants',
        'delta': 0,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"

    client_socket.sendall(response.encode('utf-8'))

    request = json.loads(read_line(client_socket))

    response = json.dumps({
        'op': '$initialise_machine',
        'delta': 0,
        'predicate': predicate_str,
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


def sort_points_for_color_distribution(points):
    return sorted(points, key=lambda p: p[0] + p[1])


def main():
    # Lade und verarbeite die Daten
    df = pd.read_csv("../data/iris.csv")
    moons = pd.read_csv("../data/1_moons.csv", sep=",")
    circles = pd.read_csv("../data/2_circles.csv", sep=",")
    blobs = pd.read_csv("../data/3_blobs.csv", sep=",")
    classification = pd.read_csv("../data/4_classification.csv", sep=",")
    universe = pd.read_csv("../data/7_universe.csv", sep=",")
    stretched = pd.read_csv("../data/9_stretched.csv", sep=",")

    X_moons = moons.to_numpy()[:, 0:2]
    y_moons = moons.to_numpy()[:, 2]
    z_moons = "moons"

    X_circles = circles.to_numpy()[:, 0:2]
    y_circles = circles.to_numpy()[:, 2]
    z_circles = "circles"

    X_blobs = blobs.to_numpy()[:, 0:2]
    y_blobs = blobs.to_numpy()[:, 2]
    z_blobs = "blobs"

    X_classification = classification.to_numpy()[:, 0:2]
    y_classification = classification.to_numpy()[:, 2]
    z_classification = "classification"

    X_universe = universe.to_numpy()[:, 0:2]
    y_universe = universe.to_numpy()[:, 2]
    z_universe = "universe"

    X_stretched = stretched.to_numpy()[:, 0:2]
    y_stretched = stretched.to_numpy()[:, 2]
    z_stretched = "stretched"

    df["species"] = LabelEncoder().fit_transform(df["species"])
    data_scaled = StandardScaler().fit_transform(df)
    X_pca = PCA(n_components=2).fit_transform(data_scaled)
    X_unique = np.unique(X_pca, axis=0)

    X_unique = X_stretched
    X_unique = np.array(random.sample(list(X_unique), min(100, len(X_unique))))

    nn = NearestNeighbors(n_neighbors=2).fit(X_unique)
    dists, _ = nn.kneighbors(X_unique)
    d_mean = dists[:, 1].mean()
    radius = 0.33 * d_mean / 2.0
    stroke = radius / 10.0

    # ADD after radius/stroke calculation
    x_min, y_min = X_unique.min(axis=0)
    x_max, y_max = X_unique.max(axis=0)

    intern_clustering(X_unique, z_stretched)

    point_map_b_format, sorted_points = generate_point_map_b_format(X_unique)
    color_map = generate_svg_with_colored_circles(radius, stroke, x_min, y_min, x_max, y_max, n=len(sorted_points))
    color_map_b_format = generate_color_map_b_format(color_map)
    clusters_b_format = generate_clusters_b_format(len(sorted_points))
    generate_points_json_from_clusters_and_points(len(sorted_points))

    try:
        port = int(sys.argv[1])
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.connect(("127.0.0.1", port))
            while True:
                point_map_b_format, sorted_points = generate_point_map_b_format(X_unique)
                color_map = generate_svg_with_colored_circles(radius, stroke, x_min, y_min, x_max, y_max, n=len(sorted_points))
                color_map_b_format = generate_color_map_b_format(color_map)
                clusters_b_format = generate_clusters_b_format(len(sorted_points))
                generate_points_json_from_clusters_and_points(len(sorted_points))
                initialize(sock, point_map_b_format, color_map_b_format, clusters_b_format)
                finished = False
                while not finished:
                    finished = ComputeMinimalDistanceAndSwitchMode(sock)
                    finished = MergeClustersFromMinDist(sock)

    except Exception as e:
        print("Verbindungsfehler:", e)


if __name__ == "__main__":
    main()

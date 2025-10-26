import sys

import socket
import json
import pandas as pd
from sklearn.decomposition import PCA
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def generate_points_json_from_clusters_and_points_3d(k, n, z_mean, z_std, target_mean, target_std):
    items = []

    # Cluster-Zentroiden (cluster1 .. clusterK) in 3D
    for i in range(1, k + 1):
        items.append({
            "id": f"cluster{i}",
            "attr": "x",
            "value": f"prj1(CENTROID_MAP({i}))"
        })
        items.append({
            "id": f"cluster{i}",
            "attr": "y",
            "value": f"prj1(prj2(CENTROID_MAP({i})))"
        })
        items.append({
            "id": f"cluster{i}",
            "attr": "r",
            "value": f"prj2(prj2(CENTROID_MAP({i})))"
        })

    # Datenpunkte (punkt1 .. punktN) in 3D
    for i in range(1, n + 1):
        # x-Koordinate
        items.append({
            "id": f"punkt{i}",
            "attr": "cx",
            "value": f"prj1(POINT_MAP({i}))"
        })
        # y-Koordinate
        items.append({
            "id": f"punkt{i}",
            "attr": "cy",
            "value": f"prj1(prj2(POINT_MAP({i})))"
        })
        # Radius aus Z-Wert
        items.append({
            "id": f"punkt{i}",
            "attr": "r",
            "value": f"(((prj2(prj2(POINT_MAP({i}))) - "
                     f"{z_mean}) / {z_std}) * {target_std}) + {target_mean}"
        })

        # Farbe je nach Cluster
        items.append({
            "id": f"punkt{i}",
            "attr": "fill",
            "value": f"CLUSTER_COLOR_MAP(CLUSTER_ALLOCATION({i}))"
        })

    visb_config = {
        "svg": "punkt_3D.svg",
        "items": items
    }

    path = os.path.join(os.getcwd(), "points_3D.json")
    with open(path, "w") as f:
        json.dump(visb_config, f, indent=2)


def generate_svg_with_colored_circles(c_anzahl, n):
    svg_header = (
        '<svg xmlns="http://www.w3.org/2000/svg"\n'
        '     width="300" height="300"\n'
        '     viewBox="-100 -100 200 200"\n'
        '     preserveAspectRatio="xMinYMin meet">\n'
    )
    svg_footer = '</svg>\n'

    colors = [
        "blue", "red", "green", "orange", "purple",
        "brown", "cyan", "magenta", "lime", "gold"
    ]

    color_map = {}
    elements = ""

    for i in range(1, c_anzahl + 1):
        color = colors[(i - 1) % len(colors)]
        color_map[i] = color
        elements += (f'  <text id="cluster{i}" x="0" y="0" font-size="0.5" '
                     f'fill="black" text-anchor="middle" alignment-baseline="middle">+</text>\n')

    for i in range(1, n + 1):
        elements += (f'  <circle id="punkt{i}" cx="0" cy="0" r="0.05" '
                     f'fill="black" stroke="black" '
                     f'stroke-width="0.01"/>\n')

    svg_content = svg_header + elements + svg_footer

    path = os.path.join(os.getcwd(), "punkt_3D.svg")
    with open(path, "w") as f:
        f.write(svg_content)

    return color_map



def initialize(client_socket, b_format_points, centroid_map_b_format, k, point_mapping, color_map):
    b_format_color_map = "{" + ", ".join(f"{key} |-> \"{val}\"" for key, val in color_map.items()) + "}"
    predicate_str = (
        f"NUMBER_CENTROIDS = {k} & "
        f"POINTS = {b_format_points} & "
        f"CLUSTERS = 1..{k} & "
        f"CENTROID_MAP = {centroid_map_b_format} & "
        f"POINT_MAP = {point_mapping} & "
        f"CLUSTER_ALLOCATION = {{}} & "
        f"CLUSTER_COLOR_MAP = {b_format_color_map}"
    )

    response = json.dumps({
        'op': '$initialise_machine',
        'delta': 0,
        'predicate': predicate_str,
        'done': False
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


def generate_point_map_b_format(X3):
    # 1..N |-> (x |-> (y |-> z))
    entries = [f"{i+1} |-> ({x} |-> ({y} |-> {z}))" for i, (x, y, z) in enumerate(X3)]
    return "{" + ", ".join(entries) + "}"


def read_line(sock):
    out = []
    while True:
        c = sock.recv(1).decode('utf-8')
        if c == '\n':
            break
        out.append(c)
    return ''.join(out)


def set_points(client_socket, points_b_format, centroid_map_b_format, centroids):
    log(client_socket)
    predicate_str = (
        f"centroid = {centroids} & "
        f"point_s = {points_b_format} & "
        f"cluster_s = 1..{centroids} & "
        f"centroid_map_in = {centroid_map_b_format}"
    )
    response = json.dumps({
        'op': "set_variables",
        'delta': 0,
        'predicate': predicate_str,
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


def log(client_socket):
    path = os.path.join(os.getcwd(), "log.txt")
    response = read_line(client_socket)
    with open(path, "a", encoding="utf-8") as f:
        f.write("response: " + response + "\n")


def simple_color_map(k):
    base = ["blue", "red", "green", "orange", "purple", "brown", "cyan", "magenta", "lime", "gold"]
    return {i: base[(i-1) % len(base)] for i in range(1, k+1)}


def assign_points_to_clusters(client_socket):
    _ = json.loads(read_line(client_socket))
    response = json.dumps({
        'op': "assign_points_to_clusters",
        'delta': 10,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


def compute_next_centroids(client_socket):
    _ = json.loads(read_line(client_socket))
    response = json.dumps({
        'op': "compute_new_centroids",
        'delta': 10,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


if __name__ == '__main__':
    # Daten laden (Iris) und auf 3D PCA projizieren
    data = pd.read_csv("../data/iris.csv", sep=',')
    blobs3d = pd.read_csv("../data/5_blobs3d.csv", sep=",")
    X_blobs3d = blobs3d.to_numpy()[:, 0:3]
    le = LabelEncoder()
    data["species"] = le.fit_transform(data["species"])

    X_scaled = StandardScaler().fit_transform(data)
    #target_mean = 10
    #target_std = 5
    #X_scaled = X_scaled * target_std + target_mean
    pca = PCA(n_components=3)
    X3 = pca.fit_transform(X_blobs3d)
    X3_unique = np.unique(X3, axis=0)  # (N,3)
    X3_unique = X_blobs3d

    z_values = X3_unique[:, 2]  # alle z-Werte
    z_mean = np.mean(z_values)
    z_std = np.std(z_values)

    target_mean = 0.05
    target_std = 0.02





    # KMeans in 3D
    k = 3
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X3_unique)
    centroids = kmeans.cluster_centers_
    centroidsB = X3_unique[np.random.choice(X3_unique.shape[0], k, replace=False)]

    # Optional: 3D-Plot (nur visuell, kannst du auch entfernen)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    cols = ['red', 'green', 'blue']
    for i in range(k):
        pts = X3_unique[labels == i]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=15, color=cols[i], alpha=0.6, label=f'Cluster {i+1}')
    ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], s=100, c='black', marker='x', label='Centroids')
    ax.set_title("KMeans on Iris (PCA 3D)")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_zlabel("PCA 3")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ---- B-Formate (3D, verschachtelte Paare) ----
    N = len(X3_unique)
    generate_svg_with_colored_circles(k, N)  # SVG-Datei mit Kreisen
    generate_points_json_from_clusters_and_points_3d(k, N,
                                                     z_mean, z_std,
                                                     target_mean, target_std)  # JSON-Datei für visuelle Darstellung

    points_set_entries = [f"({x} |-> ({y} |-> {z}))" for x, y, z in X3_unique]
    b_format_points = "{" + ", ".join(points_set_entries) + "}"          # POINTS (Menge)
    point_mapping = generate_point_map_b_format(X3_unique)                # POINT_MAP
    centroid_map_entries = [f"{i+1} |-> ({x} |-> ({y} |-> {z}))" for i, (x, y, z) in enumerate(centroidsB)]
    centroid_map_b_format = "{" + ", ".join(centroid_map_entries) + "}"   # CENTROID_MAP
    color_map = simple_color_map(k)                                       # CLUSTER_COLOR_MAP

    print(f"Anzahl Punkte: {N}")
    print(f"bfomat points" + b_format_points + "\n")
    print(f"point_mapping: {point_mapping}\n")
    print(f"centroid_map_b_format: {centroid_map_b_format}\n")
    print(f"color_map: {color_map}\n")


    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
            port = int(sys.argv[1])
            client_socket.connect(("127.0.0.1", port))

            while True:
                initialize(client_socket, b_format_points, centroid_map_b_format, k, point_mapping, color_map)
                for _ in range(20):
                    assign_points_to_clusters(client_socket)
                    compute_next_centroids(client_socket)
    except Exception as e:
        print(f"Error: {e}")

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
from sklearn.mixture import GaussianMixture
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse



def initialize(client_socket, b_format_points, centroid_map_b_format, k, point_mapping, color_map):
    b_format_color_map = "{" + ", ".join(f"{key} |-> \"{val}\"" for key, val in color_map.items()) + "}"
    predicate_str = (
        f"NUMBER_CENTROIDS = {k} & "
        f"POINTS = {b_format_points} & "
        f"CLUSTERS = 1..{k} & "
        f"CENTROID_MAP = {centroid_map_b_format} & "
        f"POINT_MAP = {point_mapping} & "
        f"CLUSTER_ALLOCATION = {{}}& "
        f"CLUSTER_COLOR_MAP = {b_format_color_map}"
    )

    response = json.dumps({
        'op': '$initialise_machine',
        'delta': 0,
        'predicate': predicate_str,
        'done': False
    }) + "\n"

    client_socket.sendall(response.encode('utf-8'))


def generate_point_map_b_format(X_small):
    point_map_entries = [
        f"{i + 1} |-> ({x} |-> {y})"
        for i, (x, y) in enumerate(X_small)
    ]
    point_map_b_format = "{" + ", ".join(point_map_entries) + "}"
    return point_map_b_format

def read_line(socket):
    result = []
    while True:
        data = socket.recv(1).decode('utf-8')
        if data == '\n':
            break
        result.append(data)
    return ''.join(result)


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
    cwd = os.getcwd()
    log_path = os.path.join(cwd, "log.txt")
    response = read_line(client_socket)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("response: " + response + "\n")


def generate_svg_with_colored_circles(c_anzahl, n):
    svg_header = (
        '<svg xmlns="http://www.w3.org/2000/svg"\n'
        '     width="200" height="200"\n'
        '     viewBox="-10 -10 50 50"\n'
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
        elements += (f'  <text id="cluster{i}" x="0" y="0" font-size="1" '
                     f'fill="black" text-anchor="middle" alignment-baseline="middle">+</text>\n')


    for i in range(1, n + 1):
        elements += (f'  <circle id="punkt{i}" cx="0" cy="0" r="0.1" '
                     f'fill="black" stroke="black" '
                     f'stroke-width="0.01"/>\n')

    svg_content = svg_header + elements + svg_footer

    path = os.path.join(os.getcwd(), "punkt.svg")
    with open(path, "w") as f:
        f.write(svg_content)

    return color_map



def generate_points_json_from_clusters_and_points(k, n):
    items = []

    # Cluster-Zentroiden (cluster1 .. clusterK)
    for i in range(1, k + 1):
        items.append({
            "id": f"cluster{i}",
            "attr": "x",
            "value": f"prj1(CENTROID_MAP({i}))"
        })
        items.append({
            "id": f"cluster{i}",
            "attr": "y",
            "value": f"prj2(CENTROID_MAP({i}))"
        })

    # Datenpunkte (punkt1 .. punktN)
    for i in range(1, n + 1):
        items.append({
            "id": f"punkt{i}",
            "attr": "cx",
            "value": f"prj1(POINT_MAP({i}))"
        })
        items.append({
            "id": f"punkt{i}",
            "attr": "cy",
            "value": f"prj2(POINT_MAP({i}))"
        })
        items.append({
            "id": f"punkt{i}",
            "attr": "fill",
            "value": f"CLUSTER_COLOR_MAP(CLUSTER_ALLOCATION({i}))"
        })

    visb_config = {
        "svg": "punkt.svg",
        "items": items
    }

    path = os.path.join(os.getcwd(), "points.json")
    with open(path, "w") as f:
        json.dump(visb_config, f, indent=2)


def assign_points_to_clusters(client_socket):
    request = json.loads(read_line(client_socket))
    response = json.dumps({
            'op': "assign_points_to_clusters",
            'delta': 10,
            'predicate': "1=1",
            'done': "false"
        }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


def compute_next_centroids(client_socket):
    request = json.loads(read_line(client_socket))
    #print("aaa")
    response = json.dumps({
        'op': "compute_new_centroids",
        'delta': 10,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))


if __name__ == '__main__':



    np.random.seed(42)

    mean1 = [1, 1]
    cov1 = [[1, 0], [0, 1]]
    data1 = np.random.multivariate_normal(mean1, cov1, 20)


    mean2 = [22, 1]
    cov2 = [[9, 0], [0, 6]]
    data2 = np.random.multivariate_normal(mean2, cov2, 200)

    data_all = np.vstack((data1, data2))


    cluster_count = 2

    kmeans = KMeans(n_clusters=cluster_count, random_state=42)
    labels = kmeans.fit_predict(data_all)
    centers = kmeans.cluster_centers_


    vals, cnts = np.unique(labels, return_counts=True)
    bigger_cluster = vals[np.argmax(cnts)]
    smaller_cluster = vals[np.argmin(cnts)]


    c0x, c1x = centers[0, 0], centers[1, 0]
    x_min, x_max = (c0x, c1x) if c0x < c1x else (c1x, c0x)

    bigger_idx = np.where(labels == bigger_cluster)[0]
    between_idx = bigger_idx[(data_all[bigger_idx, 0] > x_min) & (data_all[bigger_idx, 0] < x_max)]


    shifted_data = data_all.copy()
    if len(between_idx) >= 1:

        other_center = centers[smaller_cluster]
        dists = np.linalg.norm(shifted_data[between_idx] - other_center, axis=1)
        keep_idx = between_idx[np.argmin(dists)]


        target_x = centers[bigger_cluster, 0]
        move_idx = between_idx[between_idx != keep_idx]


        shifted_data[move_idx, 0] = shifted_data[move_idx, 0] + 0.9 * (target_x - shifted_data[move_idx, 0])
        plt.scatter(data_all[:, 0], data_all[:, 1], c="yellow", alpha=0.4, label="Originaldaten")  # neue Zeile
        plt.scatter(shifted_data[:, 0], shifted_data[:, 1], c=labels, cmap="coolwarm", alpha=0.7, label="Verschoben")
        plt.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=200, label="Cluster-Zentren")
        plt.scatter(shifted_data[keep_idx, 0], shifted_data[keep_idx, 1], c="green", edgecolors="black", s=150,
                    label="Unverändert")
        plt.legend()
        plt.title("Original vs. Verschobene Daten")
        plt.show()

    plt.figure(figsize=(10, 7))
    colors = ['red', 'green', 'blue', 'purple', 'orange']

    for i in range(cluster_count):
        cluster_points = data_all[labels == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                    s=20, color=colors[i], label=f'Cluster {i + 1}', alpha=0.6)


    centroids = kmeans.cluster_centers_
    plt.scatter(centroids[:, 0], centroids[:, 1],
                s=100, c='black', marker='x', label='Centroids')

    plt.title("KMeans Clustering on Wine PCA Data")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend()
    plt.grid(True)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

    gmm_orig = GaussianMixture(n_components=cluster_count, random_state=42).fit(data_all)
    labels_orig = gmm_orig.predict(data_all)
    centers_orig = gmm_orig.means_

    # --- GMM für verschobene Daten ---
    gmm_shift = GaussianMixture(n_components=cluster_count, random_state=42).fit(shifted_data)
    labels_shift = gmm_shift.predict(shifted_data)
    centers_shift = gmm_shift.means_


    # --- Hilfsfunktion zum Zeichnen von Kovarianz-Ellipsen ---
    def draw_ellipse(ax, mean, cov, **kwargs):
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 2 * np.sqrt(vals)
        e = Ellipse(xy=mean, width=width, height=height, angle=angle, **kwargs)
        ax.add_patch(e)



    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)


    for i in range(cluster_count):
        pts = data_all[labels_orig == i]
        axes[0].scatter(pts[:, 0], pts[:, 1], s=25, alpha=0.6, label=f"Cluster {i + 1}")
        draw_ellipse(axes[0], centers_orig[i], gmm_orig.covariances_[i], fill=False, color="black", lw=1.5)
    axes[0].scatter(centers_orig[:, 0], centers_orig[:, 1], c="black", marker="x", s=120, label="Zentren")
    axes[0].set_title("Originaldaten (GMM)")
    axes[0].legend()
    axes[0].grid(True)


    for i in range(cluster_count):
        pts = shifted_data[labels_shift == i]
        axes[1].scatter(pts[:, 0], pts[:, 1], s=25, alpha=0.6, label=f"Cluster {i + 1}")
        draw_ellipse(axes[1], centers_shift[i], gmm_shift.covariances_[i], fill=False, color="black", lw=1.5)
    axes[1].scatter(centers_shift[:, 0], centers_shift[:, 1], c="black", marker="x", s=120, label="Zentren")
    axes[1].set_title("Verschobene Daten (GMM)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

    anzahl = len(shifted_data)

    entries = [f"({x} |-> {y})" for x, y in shifted_data]
    point_mapping = generate_point_map_b_format(shifted_data)


    b_format_points = "{" + ", ".join(entries) + "}"
    k = cluster_count

    color_map = generate_svg_with_colored_circles(c_anzahl=k, n=anzahl)
    generate_points_json_from_clusters_and_points(k, anzahl)

    indices = np.random.choice(len(shifted_data), size=k, replace=False)
    centroids = shifted_data[indices]

    centroid_map_entries = [f"{i + 1} |-> ({x} |-> {y})" for i, (x, y) in enumerate(centroids)]
    centroid_map_b_format = "{" + ", ".join(centroid_map_entries) + "}"

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
            port = int(sys.argv[1])
            client_socket.connect(("127.0.0.1", port))


            while True:
                initialize(client_socket, b_format_points, centroid_map_b_format, k, point_mapping, color_map)
                for i in range(20):
                    assign_points_to_clusters(client_socket)
                    compute_next_centroids(client_socket)



    except Exception as e:
        print(f"Error: {e}")
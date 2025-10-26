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
from sklearn.neighbors import NearestNeighbors
from mpl_toolkits.mplot3d import Axes3D

import warnings
warnings.filterwarnings("ignore")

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
        'delta': 1000,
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


def generate_svg_with_colored_circles(radius, stroke, x_min, y_min, x_max, y_max, c_anzahl, n):
    width = x_max - x_min
    height = y_max - y_min
    pad = 6*radius + 4*stroke
    svg_header = (
        '<svg xmlns="http://www.w3.org/2000/svg"\n'
        ' width="1000" height="1000"\n'
        f' viewBox="{x_min - 2*pad} {y_min - 2*pad} {width + 4*pad} {height + 4*pad}"\n'
        ' preserveAspectRatio="xMinYMin meet">\n'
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

    


    for i in range(1, n + 1):
        elements += (f'  <circle id="punkt{i}" cx="0" cy="0" r="{radius*2}" '
                     f'fill="black" stroke="black" '
                     f'stroke-width="{stroke}"/>\n')

    for i in range(1, c_anzahl + 1):
        color = colors[(i - 1) % len(colors)]
        color_map[i] = color
        elements += (f'  <text id="cluster{i}" x="0" y="0" font-size="{radius*20}" '
                     f'fill="black" text-anchor="middle" '
                     f'alignment-baseline="middle" font-weight="bold">+</text>\n')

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
    finished = (int(request['finished']) == 1)
    enabledOperations = request['enabledOperations'].split(",")
    if finished:
        return True
    if "final" in enabledOperations:
        response = json.dumps({
            'op': "final",
            'delta': 1000,
            'predicate': "1=1",
            'done': "true"
        }) + "\n"
        client_socket.sendall(response.encode('utf-8'))
        return True
    response = json.dumps({
            'op': "assign_points_to_clusters",
            'delta': 1000,
            'predicate': "1=1",
            'done': "false"
        }) + "\n"
    client_socket.sendall(response.encode('utf-8'))
    return finished


def compute_next_centroids(client_socket):
    request = json.loads(read_line(client_socket))
    finished = (int(request['finished']) == 1)
    enabledOperations = request['enabledOperations'].split(",")
    if finished:
        return True
    if "final" in enabledOperations:
        response = json.dumps({
            'op': "final",
            'delta': 1000,
            'predicate': "1=1",
            'done': "true"
        }) + "\n"
        client_socket.sendall(response.encode('utf-8'))
        return True
    response = json.dumps({
        'op': "compute_new_centroids",
        'delta': 1000,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    client_socket.sendall(response.encode('utf-8'))
    return finished


def plot(data, k, title, dim):
    global centroids
    # KMeans Clustering
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(data)

    colors = ['red', 'green', 'blue', 'purple', 'orange', 'cyan', 'magenta', 'yellow']

    plt.figure(figsize=(10, 7))

    if dim == 2:
        # 2D-Plot
        for i in range(k):
            cluster_points = data[labels == i]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                        s=25, color=colors[i % len(colors)], label=f'Cluster {i + 1}', alpha=0.9)

        centroids = kmeans.cluster_centers_
        plt.scatter(centroids[:, 0], centroids[:, 1],
                    s=100, c='black', marker='x', label='Centroids')

        plt.xlabel("X")
        plt.ylabel("Y")
        plt.gca().invert_yaxis()  # optional: Achse invertieren
        plt.grid(True)

    elif dim == 3:
        # 3D-Plot
        ax = plt.axes(projection='3d')
        for i in range(k):
            cluster_points = data[labels == i]
            ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                       s=20, color=colors[i % len(colors)], label=f'Cluster {i + 1}', alpha=0.6)

        centroids = kmeans.cluster_centers_
        ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
                   s=100, c='black', marker='x', label='Centroids')

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    else:
        print(f"Dimension {dim} not supported for plotting.")
        return

    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    #data = pd.read_csv("../winequality-red.csv", sep=';')
    iris = pd.read_csv("../data/iris.csv", sep=',')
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

    le = LabelEncoder()
    iris["species"] = le.fit_transform(iris["species"])

    data_scaled = StandardScaler().fit_transform(iris)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(data_scaled)
    X_small = X_pca
    #data = np.unique(X_small, axis=0)
    data = X_universe
    X = np.asarray(data)

    nn = NearestNeighbors(n_neighbors=2).fit(X)
    dists, _ = nn.kneighbors(X)
    d_mean = dists[:, 1].mean()
    radius = 0.33 * d_mean / 2.0
    x_min, y_min = X.min(axis=0)
    x_max, y_max = X.max(axis=0)
    # Randdicke = 1/10 vom Radius
    stroke = radius / 10.0

    k = 6
    color_map = generate_svg_with_colored_circles(radius, stroke, x_min, y_min, x_max, y_max, c_anzahl=k, n=len(data))


    #######################
    plot(data, k, z_universe, dim=2)

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
            port = int(sys.argv[1])
            client_socket.connect(("127.0.0.1", port))


            while True:
                anzahl = len(data)

                entries = [f"({x} |-> {y})" for x, y in data]
                point_mapping = generate_point_map_b_format(data)

                # Als Menge formatieren
                b_format_points = "{" + ", ".join(entries) + "}"


                color_map = generate_svg_with_colored_circles(radius, stroke, x_min, y_min, x_max, y_max, c_anzahl=k, n=len(data))
                generate_points_json_from_clusters_and_points(k, anzahl)

                indices = np.random.choice(len(data), size=k, replace=False)
                centroids = data[indices]

                centroid_map_entries = [f"{i + 1} |-> ({x} |-> {y})" for i, (x, y) in enumerate(centroids)]
                centroid_map_b_format = "{" + ", ".join(centroid_map_entries) + "}"
                initialize(client_socket, b_format_points, centroid_map_b_format, k, point_mapping, color_map)
                finished = False
                while not finished:
                    finished = assign_points_to_clusters(client_socket)
                    finished = compute_next_centroids(client_socket)

                


    except Exception as e:
        print(f"Error: {e}")
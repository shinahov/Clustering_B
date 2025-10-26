import os
import random
import os
import math
os.environ["OMP_NUM_THREADS"] = '1'

from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import pandas as pd
import numpy as np
import json
import socket
import sys
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors

def intern_clustering(X_unique, num_clusters, name):
    X = np.array(X_unique)
    gmm = GaussianMixture(n_components=num_clusters, covariance_type='full', random_state=0)
    gmm.fit(X)
    labels = gmm.predict(X)

    # Plot mit Ellipsen
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['red', 'green', 'blue', 'purple', 'orange']

    for i, mean, cov, color in zip(range(num_clusters), gmm.means_, gmm.covariances_, colors):
        draw_ellipse(mean, cov, ax)
        cluster_points = X[labels == i]
        ax.scatter(cluster_points[:, 0], cluster_points[:, 1], s=20, color=color, label=f'Cluster {i + 1}')

    ax.set_title(name)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.gca().invert_yaxis()  # Optional – für ProB-Visualisierung
    plt.show()



def plot_points_means_resps(points, means, resps):

    points = np.array(points)
    means = np.array(means)
    resps = np.array(resps)

    # Farben für Cluster (RGB)
    base_colors = np.array([
        [1.0, 0.0, 0.0],   # Rot
        [0.0, 1.0, 0.0],   # Grün
        [0.0, 0.0, 1.0],   # Blau
        [1.0, 0.5, 0.0],   # Orange
        [0.5, 0.0, 0.5],   # Lila
        [0.0, 0.7, 0.7],   # Türkis
    ])

    # Farbgewichtung mit Responsibilities
    colors = resps @ base_colors[:len(means)]

    # Punkte einfärben
    plt.scatter(points[:, 0], points[:, 1], c=colors, s=40, edgecolor="k", alpha=0.7, label="Punkte")

    # Means plotten (Clusterzentren)
    plt.scatter(means[:, 0], means[:, 1], c=base_colors[:len(means)], marker="X", s=300, edgecolor="k", label="Cluster Means")

    plt.title("Punkte mit Responsibilities-Farben")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.show()


def mean_init(points, n_clusters):
    sorted_p = sorted(points, key=lambda x: (x[0] + x[1]))

    size = len(points) // n_clusters
    means = []
    for i in range(n_clusters):
        chunk = sorted_p[i * size:(i + 1) * size]
        mean_x = np.mean([point[0] for point in chunk])
        mean_y = np.mean([point[1] for point in chunk])
        means.append((mean_x, mean_y))


    return means


def generate_points_json_from_clusters_and_points(n, n_clusters):
    items = []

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
            "value": f"POINTS_COLOR({i})"
        })

    for i in range(1, n_clusters + 1):
        # Große Ellipse
        items.append({
            "id": f"cluster{i}_ellipse_large",
            "attr": "cx",
            "value": f"CLUSTER_RECORD({i})'MEAN_X"
        })
        items.append({
            "id": f"cluster{i}_ellipse_large",
            "attr": "cy",
            "value": f"CLUSTER_RECORD({i})'MEAN_Y"
        })
        items.append({
            "id": f"cluster{i}_ellipse_large",
            "attr": "rx",
            "value": f"CLUSTER_RECORD({i})'RX"
        })
        items.append({
            "id": f"cluster{i}_ellipse_large",
            "attr": "ry",
            "value": f"CLUSTER_RECORD({i})'RY"
        })
        items.append({
            "id": f"cluster{i}_ellipse_large",
            "attr": "transform",
            "value": f"\"rotate(\" ^ "
                     f"TO_STRING(CLUSTER_RECORD({i})'THETA_DEG) "
                     f"^ \" \" ^ TO_STRING(CLUSTER_RECORD({i})'MEAN_X) "
                     f"^ \" \" ^ TO_STRING(CLUSTER_RECORD({i})'MEAN_Y) ^ \")\""
        })

        # Kleine Ellipse
        items.append({
            "id": f"cluster{i}_ellipse_small",
            "attr": "cx",
            "value": f"CLUSTER_RECORD({i})'MEAN_X"
        })
        items.append({
            "id": f"cluster{i}_ellipse_small",
            "attr": "cy",
            "value": f"CLUSTER_RECORD({i})'MEAN_Y"
        })
        items.append({
            "id": f"cluster{i}_ellipse_small",
            "attr": "rx",
            "value": f"(CLUSTER_RECORD({i})'RX) / 2.0"
        })
        items.append({
            "id": f"cluster{i}_ellipse_small",
            "attr": "ry",
            "value": f"(CLUSTER_RECORD({i})'RY) / 2.0"
        })
        items.append({
            "id": f"cluster{i}_ellipse_small",
            "attr": "transform",
            "value": f"\"rotate(\" ^ "
                     f"TO_STRING(CLUSTER_RECORD({i})'THETA_DEG) "
                     f"^ \" \" ^ TO_STRING(CLUSTER_RECORD({i})'MEAN_X) "
                     f"^ \" \" ^ TO_STRING(CLUSTER_RECORD({i})'MEAN_Y) ^ \")\""
        })

        # Mittelpunkt "+"
        items.append({
            "id": f"cluster{i}_mean",
            "attr": "x",
            "value": f"CLUSTER_RECORD({i})'MEAN_X"
        })
        items.append({
            "id": f"cluster{i}_mean",
            "attr": "y",
            "value": f"CLUSTER_RECORD({i})'MEAN_Y"
        })

    visb_config = {
        "svg": "punkte_gmm.svg",
        "items": items
    }

    path = os.path.join(os.getcwd(), "points_gmm.json")
    with open(path, "w") as f:
        json.dump(visb_config, f, indent=2)


def generate_svg_with_colored_circles(n, n_clusters, radius, stroke, x_min, y_min, x_max, y_max):
    width = x_max - x_min
    height = y_max - y_min
    pad = 6 * radius + 4 * stroke
    svg_header = (
        '<svg xmlns="http://www.w3.org/2000/svg"\n'
        '     width="1000" height="1000"\n'
        f'    viewBox="{x_min - 10*pad} {y_min - 10*pad} {width + 30*pad} {height + 30*pad}"\n'
        '     preserveAspectRatio="xMinYMin meet">\n'
    )
    svg_footer = '</svg>\n'

    colors = [
        "blue", "red", "green", "orange", "purple",
        "brown", "cyan", "magenta", "lime", "gold"
    ]

    elements = ""

    elements += (f'  <rect x="{x_min - pad}" y="{y_min - pad}" '
                 f'width="{width + 2 * pad}" height="{height + 2 * pad}" '
                 f'fill="none" stroke="pink" stroke-width="{stroke}"/>\n')

    for i in range(1, n + 1):
        color = colors[(i - 1) % len(colors)]
        elements += (f'  <circle id="point{i}" cx="0" cy="0" r="{radius*2}" '
                     f'fill="{color}" stroke="black" '
                     f'stroke-width="{stroke}"/>\n')

    for i in range(1, n_clusters + 1):
        # Große Ellipse
        elements += (f'  <ellipse id="cluster{i}_ellipse_large" '
                     f'cx="0" cy="0" rx="0" ry="0" '
                     f'transform="rotate(0 0 0)" fill="none" '
                     f'stroke="red" stroke-width="{stroke}"/>\n')

        # Kleine Ellipse (
        elements += (f'  <ellipse id="cluster{i}_ellipse_small" '
                     f'cx="0" cy="0" rx="0" ry="0" '
                     f'transform="rotate(0 0 0)" fill="none" '
                     f'stroke="blue" stroke-dasharray="0.04 0.02" '
                     f'stroke-width="{stroke}"/>\n')

        # Mittelpunkt als "+"
        elements += (f'  <text id="cluster{i}_mean" x="0" y="0" '
                     f'font-size="{radius*20}" fill="black" text-anchor="middle" '
                     f'alignment-baseline="middle">+</text>\n')

    svg_content = svg_header + elements + svg_footer

    path = os.path.join(os.getcwd(), "punkte_gmm.svg")
    with open(path, "w") as f:
        f.write(svg_content)

    print(f"SVG wurde gespeichert unter: {path}")


def read_line(sock):
    result = []
    while True:
        data = sock.recv(1).decode('utf-8')
        if data == '\n':
            break
        result.append(data)
    return ''.join(result)


def compute_responsibilities(sock):
    request = json.loads(read_line(sock))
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
        sock.sendall(response.encode('utf-8'))
        return True
    response = json.dumps({
        'op': "ComputeResponsibilities",
        'delta': 1000,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    sock.sendall(response.encode('utf-8'))
    return False


def update_all_clusters(sock):
    request = json.loads(read_line(sock))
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
        sock.sendall(response.encode('utf-8'))
        return True
    response = json.dumps({
        'op': "UpdateAllClusters",
        'delta': 1000,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"
    sock.sendall(response.encode('utf-8'))
    return False


def initialize_gmm(sock, point_map_b_format,
                   cluster_map_b_format,
                   num_clusters,
                   num_points,
                   resp_b_format,
                   cluster_rgb_b_format,
                   points_rgb_b_format,
                   temp,
                   dist):
    predicate_str = (
        f"POINTS = {point_map_b_format} & "
        f"CLUSTERS = {cluster_map_b_format} & "
        f"CLUSTER_COUNT = {num_clusters} & "
        f"POINTS_COUNT = {num_points} & "
        f"RESP = {resp_b_format} & "
        f"CLUSTER_RGB = {cluster_rgb_b_format} & "
        f"POINTS_RGB = {points_rgb_b_format} & "
        f"TEMP = {temp} & "
        f"DIST = {dist}"
    )

    request = json.loads(read_line(sock))
    response = json.dumps({
        'op': '$setup_constants',
        'delta': 0,
        'predicate': "1=1",
        'done': "false"
    }) + "\n"

    sock.sendall(response.encode('utf-8'))

    request = json.loads(read_line(sock))

    response = json.dumps({
        'op': '$initialise_machine',
        'delta': 0,
        'predicate': predicate_str,
        'done': "false"
    }) + "\n"
    sock.sendall(response.encode('utf-8'))


def generate_cluster_map_b_format(num_clusters, points):
    entries = []
    means = mean_init(points, num_clusters)
    for i in range(num_clusters):
        matrix = {
            (1, 1): round(random.uniform(0.5, 1.5), 2),
            (1, 2): round(random.uniform(-0.5, 0.5), 2),
            (2, 1): round(random.uniform(-0.5, 0.5), 2),
            (2, 2): round(random.uniform(0.5, 1.5), 2)
        }
        weight = round(random.uniform(0.1, 0.9), 2)
        mean = means[i]
        matrix_str = (f'{{(1,1) |-> {matrix[(1, 1)]}, '
                      f'(1,2) |-> {matrix[(1, 2)]}, '
                      f'(2,1) |-> {matrix[(2, 1)]}, '
                      f'(2,2) |-> {matrix[(2, 2)]}}}')
        entries.append(f'{i + 1} |-> (({mean[0]}, {mean[1]}), '
                       f'({matrix_str}, {weight}))')
    cluster_map = '{' + ', '.join(entries) + '}'
    return cluster_map, means


def generate_cluster_rgb_b_format(num_clusters):
    predefined_colors = [
        (255, (0, 0)),  # Rot
        (0, (255, 0)),  # Grün
        (0, (0, 255)),  # Blau
        (255, (255, 0)),  # Gelb
        (255, (0, 255)),  # Magenta
        (0, (255, 255)),  # Cyan
        (128, (0, 0)),  # Dunkelrot
        (0, (128, 0)),  # Dunkelgrün
        (0, (0, 128)),  # Dunkelblau
    ]

    entries = []
    for i in range(num_clusters):

        if i < len(predefined_colors):
            rgb = predefined_colors[i]
        else:
            rgb = (
                random.randint(0, 255),
                (random.randint(0, 255), random.randint(0, 255))
            )
        entries.append(f'{i + 1} |-> ({rgb[0]}, ({rgb[1][0]}, {rgb[1][1]}))')

    return '{' + ', '.join(entries) + '}'


def generate_point_rgb_b_format(num_points):
    entries = []
    for i in range(1, num_points + 1):

        entries.append(f'{i} |-> (255, (255, 255))')
    return '{' + ', '.join(entries) + '}'


def generate_resp_b_format(points, means):
    entries = []
    resps = []

    for p_idx, p in enumerate(points, start=1):
        dists = [np.linalg.norm(np.array(p) - np.array(m)) for m in means]
        sigma = 0.5
        dists = [np.linalg.norm(np.array(p) - np.array(m)) for m in means]
        weights = np.exp(-(np.array(dists) ** 2) / (2 * sigma ** 2))
        s = weights.sum()
        if s == 0:
            weights = np.ones_like(weights) / len(weights)  # gleichmäßig verteilen
        else:
            weights /= s

        resps.append(weights)  # Zwischenspeichern

        for c_idx, w in enumerate(weights, start=1):
            entries.append(f'({p_idx}, {c_idx}) |-> {w:.6f}')

    resps = np.array(resps)  # in NumPy-Array umwandeln
    print(resps)
    resp_b_format = '{' + ', '.join(entries) + '}'
    return resp_b_format




def generate_point_map_b_format(points):
    # 1) POINTS-Map im B-Format
    point_entries = [f"{i+1} |-> ({x} |-> {y})" for i, (x, y) in enumerate(points)]
    points_b = "{" + ", ".join(point_entries) + "}"

    # 2) DIST-Map im B-Format (nur i<j, symmetrisch ergänzt man später in B mit Funktion D(i,j))
    dist_entries = []
    for i in range(len(points)):
        for j in range(i+1, len(points)):
            x1, y1 = points[i]
            x2, y2 = points[j]
            d = math.hypot(x1 - x2, y1 - y2)
            dist_entries.append(f"({i+1},{j+1}) |-> {d:.6f}")

    dist_b = "{" + ", ".join(dist_entries) + "}"

    return points_b, dist_b


def draw_ellipse(position, covariance, ax, color='black'):

    if covariance.shape == (2, 2):
        U, s, Vt = np.linalg.svd(covariance)
        angle = np.degrees(np.arctan2(U[1, 0], U[0, 0]))
        width, height = 2 * np.sqrt(s)
    else:
        angle = 0
        width, height = 2 * np.sqrt(covariance)

    # 1. Standardabweichungs-Ellipse (gestrichelt)
    ell_std = Ellipse(position, width, height,
                      angle=angle,
                      edgecolor=color,
                      facecolor='none',
                      linestyle='dashed',
                      linewidth=1.5)
    ax.add_patch(ell_std)

    # 2. Größere Ellipse (Skalierung 2.448 – 95%-Konfidenzbereich)
    scale = 2.448
    ell_big = Ellipse(position, width * scale, height * scale,
                      angle=angle,
                      edgecolor=color,
                      facecolor='none',
                      linestyle='solid',
                      linewidth=1.5)
    ax.add_patch(ell_big)

    # 3. Mittelwert (Mean) als schwarzes X
    ax.scatter(position[0], position[1], marker='x', color=color,
               s=100, linewidths=2, label="Mean")


def main():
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
    z = z_stretched
    X_unique = np.array(random.sample(list(X_unique), 100))


    num_clusters = 3
    temp = 1.0
    num_points = len(X_unique)

    nn = NearestNeighbors(n_neighbors=2).fit(X_unique)
    dists, _ = nn.kneighbors(X_unique)
    d_mean = dists[:, 1].mean()
    radius = 0.33 * d_mean / 2.0
    stroke = radius / 10.0

    # ADD after radius/stroke calculation
    x_min, y_min = X_unique.min(axis=0)
    x_max, y_max = X_unique.max(axis=0)

    intern_clustering(X_unique, num_clusters, z)

    idx = np.random.choice(len(X_unique), size=num_clusters, replace=False)
    random_points = X_unique[idx]

    point_map_b_format, dist = generate_point_map_b_format(X_unique)
    points_rgb_b_format = generate_point_rgb_b_format(num_points)
    cluster_map_b_format, means = generate_cluster_map_b_format(num_clusters,
                                                         random.sample(list(map(tuple, X_unique)), num_clusters)
)
    generate_points_json_from_clusters_and_points(num_points, num_clusters)
    generate_svg_with_colored_circles(num_points, num_clusters, radius, stroke, x_min, y_min, x_max, y_max)
    resp_b_format = generate_resp_b_format(X_unique, means)
    cluster_rgb_b_format = generate_cluster_rgb_b_format(num_clusters)



    try:
        port = int(sys.argv[1])
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.connect(("127.0.0.1", port))

            while True:

                point_map_b_format, dist = generate_point_map_b_format(X_unique)
                points_rgb_b_format = generate_point_rgb_b_format(num_points)
                cluster_map_b_format, means = generate_cluster_map_b_format(num_clusters, random_points)

                generate_points_json_from_clusters_and_points(num_points, num_clusters)
                generate_svg_with_colored_circles(num_points, num_clusters, radius, stroke, x_min, y_min, x_max, y_max)
                resp_b_format = generate_resp_b_format(X_unique, means)
                cluster_rgb_b_format = generate_cluster_rgb_b_format(num_clusters)

                initialize_gmm(sock,
                               point_map_b_format,
                               cluster_map_b_format,
                               num_clusters,
                               num_points,
                               resp_b_format,
                               cluster_rgb_b_format,
                               points_rgb_b_format,
                               temp,
                               dist)
                finished = False
                while not finished:
                    finished = compute_responsibilities(sock)
                    finished = update_all_clusters(sock)
                #compute_responsibilities(sock)

    except Exception as e:
        print("Verbindungsfehler:", e)


if __name__ == "__main__":
    main()

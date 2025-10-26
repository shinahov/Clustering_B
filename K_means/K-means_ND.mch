MACHINE KMeansInit_ND
DEFINITIONS
    "LibraryReals.def";

    VECTOR_SPACE == (DIM --> REAL);

    SQUARED_DIST ==
        %p,q.(p : VECTOR_SPACE & q : VECTOR_SPACE |
            SIGMA(d).(d : DIM | (p(d) - q(d)) * (p(d) - q(d)))
        );

    VECTOR_DISTANCE ==
        %p,q.(p : VECTOR_SPACE & q : VECTOR_SPACE | RSQRT(SQUARED_DIST(p,q)));

    DISTANCE_TO_CLUSTER_CENTROID ==
        %x,c,y.(x : VECTOR_SPACE & c : (CLUSTERS +-> VECTOR_SPACE) & y : CLUSTERS |
            VECTOR_DISTANCE(x, c(y))
        );

    MIN_INTER_CLUSTER_DIST ==
        %cmap.(cmap : CLUSTERS +-> VECTOR_SPACE |
            min({(i,j).(i:CLUSTERS & j:CLUSTERS & i /= j) | VECTOR_DISTANCE(cmap(i), cmap(j))})
        );

    MAX_INTRA_CLUSTER_DIAM ==
        %allocation, pmap.(allocation : 1..card(POINTS) +-> CLUSTERS &
                           pmap : 1..card(POINTS) +-> VECTOR_SPACE |
            max({(i,j).(i:dom(allocation) & j:dom(allocation) & i /= j & allocation(i) = allocation(j)) |
                  VECTOR_DISTANCE(pmap(i), pmap(j))
            })
        );

SETS
    MODE = {COMPUTE_CLUSTERS, COMPUTE_CENTROIDS, FINISHED}

CONSTANTS
    ABS
    

PROPERTIES
    ABS = %x.(x: REAL | IF x < 0.0 THEN -x ELSE x END)

VARIABLES
    D,
    DIM,
    NUMBER_CENTROIDS,
    POINTS,
    CLUSTERS,
    CENTROID_MAP,
    POINT_MAP,
    CLUSTER_ALLOCATION,
    CLUSTER_COLOR_MAP,
    Dunn,
    CLUSTER_POINTS,
    mode

INVARIANT
    D : NATURAL &
    CLUSTER_POINTS : CLUSTERS --> POW(VECTOR_SPACE) &
    DIM = 1..D &
    NUMBER_CENTROIDS : NATURAL &
    NUMBER_CENTROIDS >= 2 &
    POINTS <: VECTOR_SPACE &
    card(POINTS) >= NUMBER_CENTROIDS &
    CLUSTERS = 1..NUMBER_CENTROIDS &
    CENTROID_MAP : CLUSTERS +-> VECTOR_SPACE &
    POINT_MAP : 1..card(POINTS) +-> VECTOR_SPACE &
    ran(POINT_MAP) = POINTS &
    CLUSTER_ALLOCATION : 1..card(POINTS) +-> CLUSTERS &
    CLUSTER_COLOR_MAP : CLUSTERS +-> STRING &
    Dunn : REAL &
    mode : MODE 
    

INITIALISATION
    ANY 
        d,
        dim,
        centroid,
        point_s,
        cluster_s,
        centroid_map_in,
        point_map_in,
        cluster_allocation,
        cluster_color_map
    WHERE
        centroid : NATURAL
    THEN
        D := d;
        NUMBER_CENTROIDS := centroid;
        POINTS := point_s;
        CLUSTERS := cluster_s;
        CENTROID_MAP := centroid_map_in;
        POINT_MAP := point_map_in;
        CLUSTER_ALLOCATION := cluster_allocation;
        CLUSTER_COLOR_MAP := cluster_color_map;
        Dunn := 0.0;
        DIM := dim;
        CLUSTER_POINTS := %c.(c:CLUSTERS | POINT_MAP[ CLUSTER_ALLOCATION~[{c}] ]);
        mode := COMPUTE_CLUSTERS
    END

OPERATIONS
restart =
   SELECT mode = FINISHED THEN mode := COMPUTE_CENTROIDS END;

delta <-- get_delta =
   BEGIN delta := MIN_INTER_CLUSTER_DIST(CENTROID_MAP) END;

delta2 <-- get_delta2 =
   BEGIN delta2 := MAX_INTRA_CLUSTER_DIAM(CLUSTER_ALLOCATION, POINT_MAP) END;

assign_points_to_clusters =
SELECT mode = COMPUTE_CLUSTERS THEN
PRE
  POINT_MAP : 1..card(POINTS) +-> VECTOR_SPACE &
  CENTROID_MAP : CLUSTERS +-> VECTOR_SPACE
THEN
  ANY allocation WHERE
    allocation : 1..card(POINTS) +-> CLUSTERS &
    ∀i.(i : dom(POINT_MAP) =>
      allocation(i) : CLUSTERS &
      ∀y.(y : CLUSTERS =>
        DISTANCE_TO_CLUSTER_CENTROID(POINT_MAP(i), CENTROID_MAP, allocation(i)) <=
        DISTANCE_TO_CLUSTER_CENTROID(POINT_MAP(i), CENTROID_MAP, y)
      )
    )
  THEN
    CLUSTER_ALLOCATION := allocation ||
    CLUSTER_POINTS := %c.(c:CLUSTERS | POINT_MAP[ CLUSTER_ALLOCATION~[{c}] ]) ||
    mode := IF CLUSTER_ALLOCATION /= allocation THEN COMPUTE_CENTROIDS ELSE FINISHED END
  END
END
END;

compute_new_centroids =
SELECT mode = COMPUTE_CENTROIDS THEN
PRE
  CLUSTER_ALLOCATION : 1..card(POINTS) +-> CLUSTERS &
  POINT_MAP : 1..card(POINTS) +-> VECTOR_SPACE
THEN
  ANY new_map WHERE
    new_map : CLUSTERS +-> VECTOR_SPACE &
    ∀c.(c : CLUSTERS =>
      new_map(c) = %d.(d : DIM |
        SIGMA(i).(i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c | POINT_MAP(i)(d)) /
        real(card({i | i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c}))
      )
    )
  THEN
    CENTROID_MAP := new_map ||
    Dunn := (MIN_INTER_CLUSTER_DIST(CENTROID_MAP) / MAX_INTRA_CLUSTER_DIAM(CLUSTER_ALLOCATION, POINT_MAP)) ||
    mode := COMPUTE_CLUSTERS
  END
END
END
END

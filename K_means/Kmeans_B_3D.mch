MACHINE KMeansInit_3D
DEFINITIONS
    "LibraryReals.def";
   
    DISTANCE_TO_CLUSTER_CENTROID == 
       %x,c,y.(
          x : VECTOR_SPACE & 
          c : (NATURAL +-> VECTOR_SPACE) & 
          y : NATURAL |
        VECTOR_DISTANCE(x, c(y))
    );
    
    MIN_INTER_CLUSTER_DIST ==
        %cmap.(cmap : CLUSTERS +-> VECTOR_SPACE |
        min({(i,j).(i:CLUSTERS & j:CLUSTERS & i /= j) 
        | VECTOR_DISTANCE(cmap(i), cmap(j))})
   );
    
    MAX_INTRA_CLUSTER_DIAM ==
  %allocation, pmap.(allocation : 1..card(POINTS) +-> CLUSTERS &
                     pmap : 1..card(POINTS) +-> VECTOR_SPACE |
    max({(i,j).(i:dom(allocation) 
              & j:dom(allocation) 
              & i /= j 
              & allocation(i) = allocation(j)) |
              VECTOR_DISTANCE(pmap(i), pmap(j))
    })
  )


SETS
    MODE = {COMPUTE_CLUSTERS, COMPUTE_CENTROIDS, FINISHED}

CONSTANTS
    VECTOR_SPACE,
    VECTOR_DIFF,
    ABS,
    VECTOR_ABS,
    VECTOR_DISTANCE

VARIABLES
    NUMBER_CENTROIDS,
    POINTS,
    CLUSTERS,
    CENTROID_MAP,
    POINT_MAP,
    CLUSTER_ALLOCATION,
    CLUSTER_COLOR_MAP,
    Dunn,
    mode


PROPERTIES
    /* 3D via nested pairs: (x,(y,z)) */
    VECTOR_SPACE = REAL * (REAL * REAL) &

    VECTOR_DIFF = /*@symbolic*/ %x,y.(x : VECTOR_SPACE & y : VECTOR_SPACE |
        ABS(prj1(x) - prj1(y))
        |-> (ABS(prj1(prj2(x)) - prj1(prj2(y)))
             |-> ABS(prj2(prj2(x)) - prj2(prj2(y))))
    ) &

    VECTOR_ABS = /*@symbolic*/ %v.(v : VECTOR_SPACE |
        RSQRT( prj1(v)*prj1(v)
             + prj1(prj2(v))*prj1(prj2(v))
             + prj2(prj2(v))*prj2(prj2(v)) )
    ) &

    ABS = %x.(x: REAL | IF x < 0.0 THEN -x ELSE x END) &

    VECTOR_DISTANCE = /*@symbolic*/
        %x,y.(x : VECTOR_SPACE & y : VECTOR_SPACE | VECTOR_ABS(VECTOR_DIFF(x,y)))

    

INVARIANT
    
    NUMBER_CENTROIDS : NATURAL &
    NUMBER_CENTROIDS >= 2 &
    POINTS <: REAL * (REAL * REAL) &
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
        NUMBER_CENTROIDS := centroid;
        POINTS := point_s;
        CLUSTERS := cluster_s;
        
        CENTROID_MAP := centroid_map_in;
        POINT_MAP := point_map_in;
        CLUSTER_ALLOCATION := cluster_allocation;
        CLUSTER_COLOR_MAP := cluster_color_map;
        Dunn := 0.0;
        mode := COMPUTE_CLUSTERS
    END







OPERATIONS
restart =
   SELECT
      mode = FINISHED
   THEN
      mode := COMPUTE_CENTROIDS
   END;



delta <-- get_delta =
   BEGIN
      delta := MIN_INTER_CLUSTER_DIST(CENTROID_MAP)
   END;


delta2 <-- get_delta2 =
   BEGIN
      delta2 := MAX_INTRA_CLUSTER_DIAM(
                  CLUSTER_ALLOCATION, POINT_MAP)
   END;


assign_points_to_clusters =
SELECT
  mode = COMPUTE_CLUSTERS
THEN
PRE
  POINT_MAP : 1..card(POINTS) +-> VECTOR_SPACE &
  CENTROID_MAP : CLUSTERS +-> VECTOR_SPACE
THEN
  ANY allocation WHERE
    allocation : 1..card(POINTS) +-> CLUSTERS &
    ∀i.(i : dom(POINT_MAP) =>
      allocation(i) : CLUSTERS &
      ∀y.(y : CLUSTERS =>
        DISTANCE_TO_CLUSTER_CENTROID(POINT_MAP(i), CENTROID_MAP, allocation(i)) 
         <= DISTANCE_TO_CLUSTER_CENTROID(POINT_MAP(i), CENTROID_MAP, y)
      )
    )
  THEN
    CLUSTER_ALLOCATION := allocation ||
    mode := IF CLUSTER_ALLOCATION /= allocation 
            THEN COMPUTE_CENTROIDS ELSE FINISHED END
  END
END
END;


compute_new_centroids =
SELECT
  mode = COMPUTE_CENTROIDS
THEN
PRE
  CLUSTER_ALLOCATION : 1..card(POINTS) +-> CLUSTERS &
  POINT_MAP : 1..card(POINTS) +-> VECTOR_SPACE
THEN
  ANY new_map WHERE
    new_map : CLUSTERS +-> VECTOR_SPACE &
    ∀c.(c : CLUSTERS =>
      new_map(c) =
        (
          /* x-mean */
          SIGMA(i).(i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c | prj1(POINT_MAP(i))) /
          real(card({i | i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c}))
        )
        |->
        (
          /* (y-mean |-> z-mean) */
          SIGMA(i).(i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c | prj1(prj2(POINT_MAP(i)))) /
          real(card({i | i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c}))
          |->
          SIGMA(i).(i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c | prj2(prj2(POINT_MAP(i)))) /
          real(card({i | i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c}))
        )
    )
  THEN
    CENTROID_MAP := new_map ||
    Dunn := (MIN_INTER_CLUSTER_DIST(CENTROID_MAP)
                  /MAX_INTRA_CLUSTER_DIAM(
                  CLUSTER_ALLOCATION, POINT_MAP)) ||
    mode := COMPUTE_CLUSTERS
  END
  END
END

END
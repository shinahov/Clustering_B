MACHINE Kmeanas_B
DEFINITIONS
    "LibraryReals.def";
    "defForKmeans.def";
    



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
    Dunn_old,
    SIL_idx,
    CH_idx,
    DB_idx,
    PBM_idx,
    WG_idx,
    WB_idx,
    init,
    mode



PROPERTIES
    VECTOR_SPACE =  REAL * REAL &

    VECTOR_DIFF = /*@symbolic*/ %x,y.(x : VECTOR_SPACE & 
                                      y : VECTOR_SPACE | 
        ABS(prj1(x) - prj1(y))|-> 
        ABS(prj2(x) - prj2(y))) &
    VECTOR_ABS = /*@symbolic*/ %x.(x : VECTOR_SPACE 
            | RSQRT(prj1(x) * prj1(x) + prj2(x) * prj2(x))) &
    ABS = %x.(x: REAL | IF x < 0.0 THEN -x ELSE x END) &
    VECTOR_DISTANCE = /*@symbolic*/ 
          %x,y.(x : VECTOR_SPACE & y : VECTOR_SPACE 
            | VECTOR_ABS(VECTOR_DIFF(x,y))) 
    

INVARIANT
    
    NUMBER_CENTROIDS : NATURAL &
    NUMBER_CENTROIDS >= 2 &
    POINTS <: REAL * REAL &
    card(POINTS) >= NUMBER_CENTROIDS &
    CLUSTERS = 1..NUMBER_CENTROIDS &
    CENTROID_MAP : CLUSTERS --> VECTOR_SPACE &
    POINT_MAP : 1..card(POINTS) --> VECTOR_SPACE &
    ran(POINT_MAP) = POINTS &
    (init = TRUE => CLUSTER_ALLOCATION : 1..card(POINTS) --> CLUSTERS) &
    CLUSTER_COLOR_MAP : CLUSTERS --> STRING &
    Dunn : REAL &
    Dunn_old : REAL &
    /*Dunn >= Dunn_old &*/
    SIL_idx : REAL &
    CH_idx : REAL &
    DB_idx : REAL &
    PBM_idx : REAL &
    WG_idx : REAL &
    WB_idx : REAL &
    init : BOOL &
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
        Dunn_old := 0.0;
        SIL_idx := 0.0;
        CH_idx := 0.0;
        DB_idx := 0.0;
        PBM_idx := 0.0;
        WG_idx := 0.0;
        WB_idx := 0.0;
        init := FALSE;
        mode := COMPUTE_CLUSTERS
    END







OPERATIONS
restart =
   SELECT
      mode = FINISHED
   THEN
      mode := COMPUTE_CENTROIDS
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
    init := TRUE ||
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
      new_map(c) = (
        SIGMA(i).(i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c | prj1(POINT_MAP(i))) / 
        real(card({i | i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c})) ,
        SIGMA(i).(i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c | prj2(POINT_MAP(i))) / 
        real(card({i | i : dom(CLUSTER_ALLOCATION) & CLUSTER_ALLOCATION(i) = c}))
      )
    )
  THEN
    CENTROID_MAP := new_map ||
    /*Dunn := (MIN_INTER_CLUSTER_DIST(CENTROID_MAP)
                  /MAX_INTRA_CLUSTER_DIAM(
                  CLUSTER_ALLOCATION, POINT_MAP)) ||
    Dunn_old := Dunn ||
    SIL_idx := silhouette_index ||
    CH_idx := CH ||
    DB_idx := DB_index ||   
    PBM_idx := PBM_index ||
    WG_idx := WG_index   ||
    WB_idx := WB_index   || */
    mode := COMPUTE_CLUSTERS
  END
  END
END;


final = SELECT mode = FINISHED THEN skip END












END




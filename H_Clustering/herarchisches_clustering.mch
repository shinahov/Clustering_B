MACHINE HierarchicalClustering
DEFINITIONS
    "LibraryReals.def";
    "defForHerarch.def";

SETS
    MODE = {CALCULATE_MIN_DIST, MERGE_CLUSTER, FINISHED}


CONSTANTS
    VECTOR_SPACE,
    ABS,
    VECTOR_DIFF,
    VECTOR_ABS,
    VECTOR_DISTANCE

PROPERTIES
    VECTOR_SPACE = REAL * REAL &
    ABS = %x.(x: REAL | IF x < 0.0 THEN -x ELSE x END) &
    VECTOR_DIFF = %x,y.(x : VECTOR_SPACE & y : VECTOR_SPACE |
        ABS(prj1(x) - prj1(y)) |-> ABS(prj2(x) - prj2(y))) &
    VECTOR_ABS = %x.(x : VECTOR_SPACE |
        RSQRT(prj1(x)*prj1(x) + prj2(x)*prj2(x))) &
    VECTOR_DISTANCE = %x,y.(x : VECTOR_SPACE & y : VECTOR_SPACE |
        VECTOR_ABS(VECTOR_DIFF(x,y)))

VARIABLES
    POINTS,
    CLUSTERS,
    CLUSTER_COLOR_MAP,
    MIN_DIST,
    MIN_DIST_OLD,
    mode,
    DELTA,
    DELTA_CUR,
    CH_idx ,
    SIL_idx,
    DUNN_idx,
    DB_idx,
    WB_idx,
    WG_idx,
    CLUSTER_VON_PUNKT
    
    

INVARIANT
    POINTS : 1..card(POINTS) --> VECTOR_SPACE & 
    CLUSTERS : NATURAL +-> POW(dom(POINTS)) & 
    CLUSTER_COLOR_MAP : dom(CLUSTERS) --> STRING &
    union(ran(CLUSTERS)) = dom(POINTS)&
    MIN_DIST : struct(c1: NATURAL, c2: NATURAL, 
                      p1: VECTOR_SPACE, p2: VECTOR_SPACE, 
                      dist: REAL) &
    MIN_DIST_OLD : REAL &
    DELTA : REAL &
    DELTA_CUR : REAL &
    mode : MODE &
    CH_idx : REAL &
    SIL_idx : REAL &
    DUNN_idx : REAL &
    DB_idx : REAL &
    WB_idx : REAL &
    WG_idx : REAL &
    CLUSTER_VON_PUNKT : 1..card(POINTS) --> NATURAL 


    

INITIALISATION
  ANY p_map, color, clusters
  WHERE
    p_map : NATURAL +-> VECTOR_SPACE &
    clusters : NATURAL +-> POW(dom(p_map)) &
    color : dom(clusters) +-> STRING
  THEN
    POINTS := p_map || 
    CLUSTERS := clusters ||   
    CLUSTER_COLOR_MAP := color ||
    MIN_DIST := rec(c1: 0, c2: 0,
                    p1: (0.0 |-> 0.0), p2: (0.0 |-> 0.0),
                    dist: 0.0)  ||
    MIN_DIST_OLD := 0.0  ||
    mode := CALCULATE_MIN_DIST ||
    DELTA := 0.0 ||
    DELTA_CUR := 0.0 ||
    CH_idx := 0.0 ||
    SIL_idx := 1.0 ||
    DUNN_idx := 0.0 ||
    DB_idx := 0.0 ||
    WB_idx := 0.0 ||
    WG_idx := 0.0 ||
    CLUSTER_VON_PUNKT := { p ↦ c | c ∈ dom(clusters) & p ∈ clusters(c) }


  END

OPERATIONS

ComputeMinimalDistanceAndSwitchMode =
SELECT 
    mode = CALCULATE_MIN_DIST
  THEN
PRE
  CLUSTERS : NATURAL +-> POW(dom(POINTS))
THEN
  ANY i, j, p1, p2 WHERE
    i : dom(CLUSTERS) &
    j : dom(CLUSTERS) &
    i /= j &
    p1 : CLUSTERS(i) &
    p2 : CLUSTERS(j) &
    VECTOR_DISTANCE(POINTS(p1), POINTS(p2)) =
      min(UNION(i2,j2,p12,p22).(
        i2 : dom(CLUSTERS) & j2 : dom(CLUSTERS) & i2 /= j2 &
        p12 : CLUSTERS(i2) & p22 : CLUSTERS(j2) |
        { VECTOR_DISTANCE(POINTS(p12), POINTS(p22)) }))
  THEN
    MIN_DIST := rec(
      c1: i,
      c2: j,
      p1: POINTS(p1),
      p2: POINTS(p2),
      dist: VECTOR_DISTANCE(POINTS(p1), POINTS(p2))
    ) ||
    MIN_DIST_OLD := MIN_DIST'dist ||
    mode := MERGE_CLUSTER
    
  END
END
END;

MergeClustersFromMinDist =
  SELECT 
    mode = MERGE_CLUSTER
  THEN
    CLUSTERS := (CLUSTERS <+ {
                  MIN_DIST'c1 |-> (CLUSTERS(MIN_DIST'c1) \/ CLUSTERS(MIN_DIST'c2))
                }) \ { MIN_DIST'c2 |-> CLUSTERS(MIN_DIST'c2) } ||

    CLUSTER_COLOR_MAP := CLUSTER_COLOR_MAP \ 
                         { MIN_DIST'c2 |-> CLUSTER_COLOR_MAP(MIN_DIST'c2) } ||

    CLUSTER_VON_PUNKT := (rel(
      (CLUSTERS <+ {
        MIN_DIST'c1 |-> (CLUSTERS(MIN_DIST'c1) \/ CLUSTERS(MIN_DIST'c2))
      }) \ { MIN_DIST'c2 |-> CLUSTERS(MIN_DIST'c2) }
    ))~ ||
    DELTA_CUR := MIN_DIST'dist - MIN_DIST_OLD ||
    DELTA := DELTA_CUR ||
    /*CH_idx := CH || 
    SIL_idx := silhouette_index || 

    DUNN_idx := DUNN_INDEX || 
    DB_idx := DB_index || 
    WB_idx := WB_index ||
    WG_idx := WG_index || */
    
    mode := IF  SIL_idx > (silhouette_index * 6.0)
            THEN FINISHED ELSE CALCULATE_MIN_DIST END
END;

delta <-- get_delta =
   BEGIN
      delta := DELTA_CUR
   END;

final = SELECT mode = FINISHED THEN skip END



END













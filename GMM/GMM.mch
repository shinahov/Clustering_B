MACHINE GMM
DEFINITIONS
    "LibraryReals.def";
    "LibraryStrings.def";
    "defForGMM.def";
    

SETS
    MODE = {E_STEP, M_STEP, FINISHED}




CONSTANTS
    Pi,
    SCALE

PROPERTIES
    Pi = 3.14159 &
    SCALE = 2.448

   



VARIABLES
    CLUSTERS,    
    CLUSTER_COUNT,
    POINTS,
    POINTS_COUNT,
    RESP,
    OLD_RESP,
    CLUSTER_RGB,
    POINTS_RGB,
    POINTS_COLOR,
    CLUSTER_RECORD,
    RESP_DELTA_PREV,
    RESP_DELTA_NOW,
    CH_idx,
    SIL_idx,
    AIC,
    BIC,
    DIST,
    TEMP,
    mode

INVARIANT
    RESP : RESP_TYPE --> REAL &
    OLD_RESP : RESP_TYPE --> REAL &
    RESP_DELTA_PREV : REAL &
    RESP_DELTA_NOW : REAL &
    SIL_idx : REAL &
    CH_idx : REAL &
    AIC : REAL &
    BIC : REAL &
    TEMP : REAL &
    DIST : (dom(POINTS) × dom(POINTS)) +-> REAL & 


    RESP : (dom(POINTS)× dom(CLUSTERS)) --> REAL & 
    CLUSTERS : 1..CLUSTER_COUNT --> CLUSTER_TYPE & 
    CLUSTERS : NATURAL +-> CLUSTER_TYPE &
    CLUSTER_RGB : 1..CLUSTER_COUNT --> RGB &
    POINTS: NATURAL +-> VECTOR_SPACE &
    POINTS_RGB : 1..POINTS_COUNT --> RGB &
    POINTS_COLOR : NATURAL +-> STRING &
    CLUSTER_RECORD : NATURAL +->
    struct(
        RX: REAL,           /* Hauptachsenlänge (Große Achse) */
        RY: REAL,           /* Nebenachsenlänge (Kleine Achse) */
        MEAN_X: REAL,       /* Mittelpunkt x */
        MEAN_Y: REAL,       /* Mittelpunkt y */
        THETA_DEG: REAL     /* Rotationswinkel in Grad */
    ) &



    CLUSTER_COUNT : NATURAL &
    POINTS_COUNT : NATURAL & 

    mode : MODE



INITIALISATION
    ANY 
        clusters,
        cluster_count,
        points_count,
        points,
        cluster_rgb,
        points_rbg,
        resp,
        temp, 
        dist
    WHERE
        cluster_count : NATURAL
    THEN
        CLUSTERS := clusters;
        CLUSTER_COUNT := cluster_count;
        POINTS_COUNT := points_count;
        POINTS := points;
        RESP := resp;
        OLD_RESP := resp;
        CLUSTER_RGB := cluster_rgb;
        POINTS_RGB := points_rbg;
        DIST := dist;
        TEMP := temp;
        mode := E_STEP ;
        POINTS_COLOR := {1 |-> "rgb(84,0,0)"};
        RESP_DELTA_PREV := 0.0;
        RESP_DELTA_NOW := 1000.0;
        SIL_idx := 0.0;
        CH_idx := 0.0;
        
        AIC := 0.0;
        BIC := 0.0;
        CLUSTER_RECORD :=
        {
          1|->  rec(RX: 6.0, 
                    RY: 2.5, 
                    MEAN_X: 50.0, 
                    MEAN_Y: 60.0, 
                    THETA_DEG: 90.0)
        }
    END

 
    
OPERATIONS


ComputeResponsibilities =
SELECT
  mode = E_STEP
THEN
PRE
    CLUSTERS : 1..CLUSTER_COUNT +-> CLUSTER_TYPE &
    POINTS : NATURAL +-> VECTOR_SPACE
THEN
    RESP := { z |-> w |
           z : dom(POINTS) * dom(CLUSTERS) &
           w = (prj2(prj2(CLUSTERS(prj2(z)))) * 
                          GAUSS_DENSITY(POINTS(prj1(z)), 
                     prj1(CLUSTERS(prj2(z))), 
               prj1(prj2(CLUSTERS(prj2(z)))))) /
               SIGMA(j).(j : dom(CLUSTERS) |
                    prj2(prj2(CLUSTERS(j))) * 
                         GAUSS_DENSITY(POINTS(prj1(z)),
                prj1(CLUSTERS(j)), prj1(prj2(CLUSTERS(j))))
               )
        }  ||
 

    CLUSTER_RECORD :=
    { p |-> w |
        p : dom(CLUSTERS) &
        w = rec(
        RX: SCALE * RSQRT(EIGENVALUE_LARGE(prj1(prj2(CLUSTERS(p))))),
        RY: SCALE * RSQRT(EIGENVALUE_SMALL(prj1(prj2(CLUSTERS(p))))),
        MEAN_X: prj1(prj1(CLUSTERS(p))),
        MEAN_Y: prj2(prj1(CLUSTERS(p))),
        THETA_DEG: (EIGENVECTOR_ANGLE(prj1(prj2(CLUSTERS(p)))) 
                                                   * 180.0) / Pi
        )
    } ||
    mode := M_STEP ||
    OLD_RESP := RESP ||
    RESP_DELTA_PREV := RESP_DELTA_NOW ||
    RESP_DELTA_NOW :=
    SIGMA(x).(x : dom(RESP) |
      RABS(RESP(x) - OLD_RESP(x))
    )
    

END

END; 

UpdateAllClusters =
SELECT
  mode = M_STEP
THEN
PRE
    CLUSTERS : 1..CLUSTER_COUNT +-> CLUSTER_TYPE &
    POINTS : NATURAL +-> VECTOR_SPACE &
    RESP : (dom(POINTS) × dom(CLUSTERS)) +-> REAL
THEN
    CLUSTERS := { c |-> w |
            c : dom(CLUSTERS) &
            w = ( 
                  ( SIGMA(p).(p : dom(POINTS) | 
                          RESP((p, c)) * prj1(POINTS(p))) /
                    SIGMA(p).(p : dom(POINTS) | 
                          RESP((p, c))),

                    SIGMA(p).(p : dom(POINTS) | 
                          RESP((p, c)) * prj2(POINTS(p))) /
                    SIGMA(p).(p : dom(POINTS) | 
                          RESP((p, c)))
                  ), 

                  (
                    {
                (1,1) |-> SIGMA(p).(p : dom(POINTS) |
                            RESP((p, c)) *
                            (prj1(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) |
                            RESP((p, c)) * 
                             prj1(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))))) *
                            (prj1(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)) * 
                             prj1(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))))) 
                          ) / SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))),

                (1,2) |-> SIGMA(p).(p : dom(POINTS) |
                            RESP((p, c)) *
                            (prj1(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)) * 
                            prj1(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))))) *
                            (prj2(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)) * 
                            prj2(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)))))
                          ) / SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))),

                (2,1) |-> SIGMA(p).(p : dom(POINTS) |
                            RESP((p, c)) *
                            (prj2(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)) * 
                             prj2(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))))) *
                            (prj1(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)) * 
                             prj1(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))))) 
                          ) / SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))),

                (2,2) |-> SIGMA(p).(p : dom(POINTS) |
                            RESP((p, c)) *
                            (prj2(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) |
                            RESP((p, c)) * 
                             prj2(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))))) *
                            (prj2(POINTS(p)) - 
                         (SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)) * 
                             prj2(POINTS(p))) / 
                          SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)))))
                          ) / SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c)))
            },

                    /* Gewicht */
                    SIGMA(p).(p : dom(POINTS) | 
                            RESP((p, c))) / 
                            real(card(dom(POINTS)))
                  )
                )
        } ||

    POINTS_RGB :=
        { p |-> w |
            p : dom(POINTS) &
            w = (
                floor(SIGMA(c).(c : dom(CLUSTERS) | 
                   RESP((p, c)) * real(prj1(CLUSTER_RGB(c)))) / 
                                  real(CLUSTER_COUNT)),
                (
                floor(SIGMA(c).(c : dom(CLUSTERS) | 
                   RESP((p, c)) * real(prj1(prj2(CLUSTER_RGB(c))))) /
                                  real(CLUSTER_COUNT)),
                floor(SIGMA(c).(c : dom(CLUSTERS) | 
                   RESP((p, c)) * real(prj2(prj2(CLUSTER_RGB(c))))) / 
                                  real(CLUSTER_COUNT))
                )
            )
        } ||
    POINTS_COLOR :=
    { p |-> w |
        p : dom(POINTS) &
        w = "rgb(" ^
            TO_STRING(floor(SIGMA(c).(c : dom(CLUSTERS) | 
         RESP((p, c)) * real(prj1(CLUSTER_RGB(c)))))) ^ "," ^
            TO_STRING(floor(SIGMA(c).(c : dom(CLUSTERS) | 
         RESP((p, c)) * real(prj1(prj2(CLUSTER_RGB(c))))))) ^ "," ^
            TO_STRING(floor(SIGMA(c).(c : dom(CLUSTERS) | 
         RESP((p, c)) * real(prj2(prj2(CLUSTER_RGB(c))))))) ^ ")"
    } ||
    /*AIC := AIC_VAL ||
    BIC := BIC_VAL ||
    SIL_idx := SILHOUETTE ||
    CH_idx := CH_INDEX || */

    mode := IF  RLEQ((RABS(RESP_DELTA_PREV - RESP_DELTA_NOW)), 0.1) 
            THEN FINISHED ELSE E_STEP END
END

END;

final = SELECT mode = FINISHED THEN skip END;

getmode <-- get_mode =
    BEGIN getmode := mode END
 





END

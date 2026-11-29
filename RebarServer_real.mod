MODULE RebarServer
    !=====================================================================
    ! Socket server: Python sends targets, robot moves.   (v4: camera look + weld circle)
    !
    ! Protocol (one message -> one reply, ASCII, max 80 chars):
    !   "P"              ping                                  -> "OK"
    !   "W;<pose>"       set cage frame (wobjCage.uframe)       -> "OK"
    !   "T;<pose>"       set camera tool frame (tCam.tframe)    -> "OK"
    !   "X;<pose>"       set torch tool frame (tTorch.tframe)   -> "OK"
    !   "S;<num>"        set arc radius around the upper bar    -> "OK"
    !   "U;<num>"        set torch lean at the arc sides (deg)  -> "OK"
    !   "Z;<num>"        X-Z arc: constant side lean (deg, + = towards cage +Y) -> "OK"
    !   "J;<num>"        arc plane: 1 = Y-Z around upper bar, 2 = X-Z around lower bar -> "OK"
    !   "A;<pose>"       torch: half circle around the upper bar, torch rotating with it -> "DONE"/"NO"
    !   "R;<pose>"       torch can visit this crossing safely?  -> "YES" / "NO"
    !   "V;<pose>"       torch: approach from above, touch, retract  -> "DONE" / "NO"
    !   "O;<pose>"       torch: approach, CIRCLE around crossing, retract -> "DONE" / "NO"
    !   "K;<pose>"       move camera (tCam) to look pose        -> "DONE" / "NO"
    !   "N;<pose>"       small straight camera move from the current pose (calibration) -> "DONE" / "NO"
    !   "B"              torch tip position in robot base (wobj0) -> "[x,y,z]"
    !   "F" / "G"        flange position / orientation in wobjCage -> "[x,y,z]" / "[q1,q2,q3,q4]"
    !   "C"              torch tip position in wobjCage         -> "[x,y,z]"
    !   "H"              go home                                -> "DONE"
    !   "Q"              quit                                   -> "BYE"
    ! <pose> = [[x,y,z],[q1,q2,q3,q4]]  in mm, quaternion w,x,y,z
    !
    ! Safety: every checked pose keeps the flange 10 cm above the cage top, the upper arm
    ! below MAX_AX2 lean, one arm posture (no flips), straight lift before each transfer.
    !=====================================================================

    ! Virtual controller: "127.0.0.1".  Real OmniCore via the Management port: "192.168.125.1"
    CONST string SERVER_IP := "192.168.125.1";
    CONST num SERVER_PORT := 1025;

    ! Torch TCP = nesseler's calibrated tool_tGun (module prc_project). Load: our 2 kg estimate.
    PERS tooldata tTorch := [TRUE,[[-24.8862,1.59206,361.144],[0.9512251,-0.0035675506,0.308475,0.0011569201]],[2.0,[40,0,150],[1,0,0,0],0,0,0]];
    ! Camera "look point" tool - set by Python (step5b) with "T". Same payload as the torch.
    PERS tooldata tCam := [TRUE,[[0,0,300],[1,0,0,0]],[2.0,[40,0,150],[1,0,0,0],0,0,0]];
    ! Tool used by the current command (copy of tTorch or tCam)
    PERS tooldata tAct := [TRUE,[[0,0,300],[1,0,0,0]],[2.0,[40,0,150],[1,0,0,0],0,0,0]];

    ! Cage coordinate system (corner of the cage = PXML origin). Python sets it with "W".
    PERS wobjdata wobjCage := [FALSE,TRUE,"",[[200.2,-539.3,-158.3],[1,0,0,0]],[[0,0,0],[1,0,0,0]]];

    ! Safe home position - CHECK on the real robot before using "H"
    CONST jointtarget jHome := [[0,0,0,0,30,0],[9E9,9E9,9E9,9E9,9E9,9E9]];

    CONST num APPROACH := 100;      ! mm, stand-off along the torch axis before/after each crossing
    CONST num DWELL := 0.5;         ! s, time at the crossing for "V"
    CONST num CIRCLE_R := 6;        ! mm, radius of the weld circle around the crossing
    CONST num STANDOFF := 10;       ! mm, torch tip stays this far back from the contact point while circling
    CONST num MAX_JOINT_JUMP := 60; ! deg, max joint change between approach and crossing
    CONST num MAX_POSTURE := 100;   ! deg, max change of axes 3-6 vs. the reference posture (no arm flips)
    ! Working region: nothing of the robot below the top face of the cage
    CONST num CAGE_TOP := 370;      ! mm, top face of the cage in wobjCage (from the STL)
    CONST num FLANGE_CLEAR := 100;  ! mm, flange must stay this far above the top face
    CONST num MAX_AX2 := 70;        ! deg, upper arm max lean forward from vertical
    CONST num SAFE_ABOVE := 120;    ! mm, transfers between crossings happen with the TCP at least this high above the cage top
    CONST num LIFT := 80;           ! mm, straight-up lift before moving to the next target
    CONST num AX6_LIM := 270;       ! deg, axis 6 range of the GoFa (+-)
    CONST num AX4_LIM := 175;       ! deg, keep axis 4 inside this (+-) along the arc

    VAR socketdev server;
    VAR socketdev client;
    VAR string msg;
    VAR string cmd;
    VAR string arg;
    VAR pose p;
    VAR robtarget tgt;
    VAR robtarget app;
    VAR robtarget mid;
    VAR robtarget fl;
    VAR robtarget c1;
    VAR robtarget c2;
    VAR robtarget c3;
    VAR robtarget c4;
    VAR jointtarget jt;
    VAR jointtarget jtApp;
    VAR jointtarget jtTgt;
    VAR num appDist := 100;
    VAR num arcR := 9;              ! radius of the arc around the upper bar (bar radius 6 + gap), set with "S"
    VAR num numVal;
    VAR num arcPlane := 1;          ! 1 = arc in cage Y-Z plane (around a bar along X), 2 = X-Z plane (around a bar along Y)
    VAR num sideTilt := 0;          ! deg, extra constant lean about cage X (towards the crossing) for plane 2, set with "Z"
    VAR num arcTilt := 30;          ! deg, torch lean at the sides of the arc (0 = no rotation), set with "U"
    VAR num arcA;
    VAR pose pr;
    VAR pose pr2;
    VAR robtarget ap{7};
    VAR bool okArc;
    VAR zonedata zn;
    VAR num tl;                     ! lean actually used for this crossing
    VAR num extUsed := 0;           ! mm the torch had to stay further away (wire stick-out must grow by this)
    CONST num EXT_STEP := 5;        ! mm per step when backing off
    CONST num EXT_MAX := 20;        ! mm max back-off
    CONST num SING_LIM := 8;        ! deg, axis 5 closer to 0 than this = too near the wrist singularity
    VAR num raw6;                   ! axis 6 of the crossing as calculated
    VAR num raw4;
    VAR num sh6;                    ! full turns added by NearestTurn (0 / +-360)
    VAR num prev4;
    VAR num prev6;
    VAR num cont6;                  ! axis 6 followed continuously along the arc (real value)
    VAR num cont4;                  ! axis 4 followed continuously along the arc (real value)
    VAR num dd;
    VAR string why := "";           ! why the lean had to be reduced (sent back to Python)
    VAR num mode := 1;              ! 1 = torch, 2 = camera (separate reference postures)
    VAR jointtarget jRefs{2};
    VAR bool refSets{2} := [FALSE, FALSE];

    PROC RebarMain()
        ConfL\Off;
        ConfJ\Off;
        SingArea\Wrist;                ! near a wrist singularity: tiny orientation deviation instead of axis 4/6 spinning
        WHILE TRUE DO
            SocketClose server;
            SocketClose client;
            SocketCreate server;
            SocketBind server, SERVER_IP, SERVER_PORT;
            SocketListen server;
            TPWrite "RebarServer: waiting on port "\Num:=SERVER_PORT;
            SocketAccept server, client \Time:=WAIT_MAX;
            TPWrite "RebarServer: client connected";
            Serve;
            TPWrite "RebarServer: client gone, listening again";
        ENDWHILE
    ENDPROC

    PROC Serve()
        WHILE TRUE DO
            SocketReceive client \Str:=msg \Time:=WAIT_MAX;
            cmd := StrPart(msg, 1, 1);
            arg := "";
            IF StrLen(msg) > 2 arg := StrPart(msg, 3, StrLen(msg) - 2);

            TEST cmd
            CASE "P":
                SocketSend client \Str:="OK";
            CASE "C":
                tgt := CRobT(\Tool:=tTorch \WObj:=wobjCage);
                SocketSend client \Str:=ValToStr(tgt.trans);
            CASE "B":
                tgt := CRobT(\Tool:=tTorch \WObj:=wobj0);
                SocketSend client \Str:=ValToStr(tgt.trans);
            CASE "F":
                tgt := CRobT(\Tool:=tool0 \WObj:=wobjCage);
                SocketSend client \Str:=ValToStr(tgt.trans);
            CASE "G":
                tgt := CRobT(\Tool:=tool0 \WObj:=wobjCage);
                SocketSend client \Str:=ValToStr(tgt.rot);
            CASE "H":
                MoveAbsJ jHome, v200, fine, tTorch;
                SocketSend client \Str:="DONE";
            CASE "W":
                IF StrToVal(arg, p) THEN
                    wobjCage.uframe := p;
                    refSets{1} := FALSE;
                    refSets{2} := FALSE;
                    SocketSend client \Str:="OK";
                ELSE
                    SocketSend client \Str:="BADPOSE";
                ENDIF
            CASE "S":
                ! arc radius around the upper bar, mm
                IF StrToVal(arg, numVal) THEN
                    arcR := numVal;
                    SocketSend client \Str:="OK";
                ELSE
                    SocketSend client \Str:="BADNUM";
                ENDIF
            CASE "J":
                ! arc plane: 1 = Y-Z (around the upper bar), 2 = X-Z (around the lower bar)
                IF StrToVal(arg, numVal) THEN
                    arcPlane := numVal;
                    SocketSend client \Str:="OK";
                ELSE
                    SocketSend client \Str:="BADNUM";
                ENDIF
            CASE "Z":
                ! constant side lean for the X-Z arc: + leans towards cage +Y (robot's left)
                IF StrToVal(arg, numVal) THEN
                    sideTilt := numVal;
                    SocketSend client \Str:="OK";
                ELSE
                    SocketSend client \Str:="BADNUM";
                ENDIF
            CASE "U":
                ! torch lean at the sides of the arc, deg
                IF StrToVal(arg, numVal) THEN
                    arcTilt := numVal;
                    SocketSend client \Str:="OK";
                ELSE
                    SocketSend client \Str:="BADNUM";
                ENDIF
            CASE "A":
                ! half circle AROUND the upper bar (bar runs along cage X): side -> over the top -> side,
                ! torch rotates with it so the nozzle keeps pointing at the bar (lean = arcTilt at the sides).
                ! <pose> = point on the AXIS of the upper bar at the crossing.
                tAct := tTorch;
                mode := 1;
                appDist := APPROACH;
                IF NOT MakeTarget(arg) THEN
                    SocketSend client \Str:="BADPOSE";
                ELSEIF NOT PlanVisit() THEN
                    SocketSend client \Str:="NO";
                ELSE
                    ! full lean if the wrist can do it, otherwise half, otherwise none
                    ! full lean -> half -> none; if still impossible, keep the torch EXT_STEP mm further away and retry
                    okArc := FALSE;
                    why := "";
                    extUsed := 0;
                    WHILE (NOT okArc) AND extUsed <= EXT_MAX DO
                        tl := arcTilt;
                        FOR attempt FROM 1 TO 3 DO
                            IF NOT okArc THEN
                                IF attempt = 2 tl := arcTilt / 2;
                                IF attempt = 3 tl := 0;
                                okArc := ArcPoints(tl);
                            ENDIF
                        ENDFOR
                        IF NOT okArc extUsed := extUsed + EXT_STEP;
                    ENDWHILE
                    IF NOT okArc THEN
                        SocketSend client \Str:="NO " + why;
                    ELSE
                        LiftAndGo app, jtApp;
                        ! straight down WITHOUT tilt to 30 mm above the arc start
                        c2 := c1;
                        c2.rot := tgt.rot;
                        MoveL c2, v50, fine, tAct \WObj:=wobjCage;
                        ! tilt in place (tip stays where it is)
                        MoveL c1, v20, fine, tAct \WObj:=wobjCage;
                        MoveL ap{1}, v20, fine, tAct \WObj:=wobjCage;
                        FOR i FROM 2 TO 7 DO
                            zn := z1;
                            IF i = 7 zn := fine;
                            MoveL ap{i}, v10, zn, tAct \WObj:=wobjCage;
                        ENDFOR
                        MoveL c4, v20, fine, tAct \WObj:=wobjCage;
                        ! straighten up in place, then straight up
                        c3 := c4;
                        c3.rot := tgt.rot;
                        MoveL c3, v20, fine, tAct \WObj:=wobjCage;
                        MoveL app, v100, fine, tAct \WObj:=wobjCage;
                        SocketSend client \Str:="DONE tilt " + NumToStr(tl, 0) + " ext " + NumToStr(extUsed, 0)
                            + " a5=" + NumToStr(jtTgt.robax.rax_5, 0) + " " + why;
                    ENDIF
                ENDIF
            CASE "X":
                ! set the torch tool frame (Python uses [[0,0,0],[1,0,0,0]] = drive the flange directly)
                IF StrToVal(arg, p) THEN
                    tTorch.tframe := p;
                    refSets{1} := FALSE;
                    SocketSend client \Str:="OK";
                ELSE
                    SocketSend client \Str:="BADPOSE";
                ENDIF
            CASE "T":
                IF StrToVal(arg, p) THEN
                    tCam.tframe := p;
                    refSets{2} := FALSE;
                    SocketSend client \Str:="OK";
                ELSE
                    SocketSend client \Str:="BADPOSE";
                ENDIF
            CASE "R", "V", "O":
                tAct := tTorch;
                mode := 1;
                appDist := APPROACH;
                IF NOT MakeTarget(arg) THEN
                    SocketSend client \Str:="BADPOSE";
                ELSEIF NOT PlanVisit() THEN
                    SocketSend client \Str:="NO";
                ELSEIF cmd = "R" THEN
                    SocketSend client \Str:="YES";
                ELSEIF cmd = "V" THEN
                    LiftAndGo app, jtApp;
                    MoveL tgt, v50, fine, tAct \WObj:=wobjCage;
                    WaitTime DWELL;
                    MoveL app, v100, fine, tAct \WObj:=wobjCage;
                    SocketSend client \Str:="DONE";
                ELSE
                    ! weld circle around the crossing, STANDOFF mm back from the contact point
                    IF NOT CirclePoints() THEN
                        SocketSend client \Str:="NO";
                    ELSE
                        LiftAndGo app, jtApp;
                        MoveL c1, v50, fine, tAct \WObj:=wobjCage;
                        MoveC c2, c3, v10, z1, tAct \WObj:=wobjCage;
                        MoveC c4, c1, v10, fine, tAct \WObj:=wobjCage;
                        MoveL app, v100, fine, tAct \WObj:=wobjCage;
                        SocketSend client \Str:="DONE";
                    ENDIF
                ENDIF
            CASE "N":
                ! small straight move of the camera point from the CURRENT pose, current arm configuration
                ! (no re-planning, no lift) - used for the camera calibration moves
                tAct := tCam;
                IF NOT MakeTarget(arg) THEN
                    SocketSend client \Str:="BADPOSE";
                ELSEIF NOT Reachable(tgt) THEN
                    SocketSend client \Str:="NO";
                ELSE
                    MoveL tgt, v20, fine, tAct \WObj:=wobjCage;
                    SocketSend client \Str:="DONE";
                ENDIF
            CASE "K":
                tAct := tCam;
                mode := 2;
                appDist := 0;
                IF NOT MakeTarget(arg) THEN
                    SocketSend client \Str:="BADPOSE";
                ELSEIF NOT PlanVisit() THEN
                    SocketSend client \Str:="NO";
                ELSE
                    LiftAndGo tgt, jtTgt;
                    SocketSend client \Str:="DONE";
                ENDIF
            CASE "Q":
                SocketSend client \Str:="BYE";
                RETURN;
            DEFAULT:
                SocketSend client \Str:="UNKNOWN";
            ENDTEST
        ENDWHILE
    ERROR
        IF ERRNO = ERR_SOCK_CLOSED THEN
            RETURN;
        ENDIF
    ENDPROC

    ! lift straight up from where we are, then go to the checked joint values
    ! height of the TORCH TIP (tTorch) in the cage frame for joint values j - used for all safe heights
    FUNC num TipZ(jointtarget j)
        VAR robtarget rt;
        rt := CalcRobT(j, tTorch \WObj:=wobjCage);
        RETURN rt.trans.z;
    ENDFUNC

    ! Safe transfer: straight up to the safe height, across at that height, straight down to dest.
    PROC LiftAndGo(robtarget dest, jointtarget j)
        VAR jointtarget cur;
        VAR jointtarget jHi;
        VAR robtarget hi;
        VAR num liftH;
        cur := CJointT();
        liftH := LIFT;
        ! big wrist rotation coming (other arm configuration): get well clear of the cage first
        IF Abs(j.robax.rax_4 - cur.robax.rax_4) > 60 OR Abs(j.robax.rax_6 - cur.robax.rax_6) > 90 liftH := LIFT + 200;
        ! 1) straight up until the TORCH TIP is SAFE_ABOVE over the cage top
        mid := CRobT(\Tool:=tAct \WObj:=wobjCage);
        mid.trans.z := mid.trans.z + liftH;
        IF Reachable(mid) THEN
            IF TipZ(jt) < CAGE_TOP + SAFE_ABOVE mid.trans.z := mid.trans.z + (CAGE_TOP + SAFE_ABOVE - TipZ(jt));
        ENDIF
        IF Reachable(mid) MoveL mid, v100, fine, tAct \WObj:=wobjCage;
        ! 2) across at that height, above the destination (exact checked configuration)
        hi := dest;
        IF hi.trans.z < mid.trans.z hi.trans.z := mid.trans.z;
        IF Reachable(hi) THEN
            IF TipZ(jt) < CAGE_TOP + SAFE_ABOVE hi.trans.z := hi.trans.z + (CAGE_TOP + SAFE_ABOVE - TipZ(jt));
        ENDIF
        IF Reachable(hi) THEN
            jHi := jt;
            NearestTurn jHi;
            MoveAbsJ jHi, v100, fine, tAct;
            ! 3) straight down, orientation unchanged
            MoveL dest, v50, fine, tAct \WObj:=wobjCage;
        ELSE
            MoveAbsJ j, v100, fine, tAct;
        ENDIF
    ENDPROC

    ! 7 points of the half circle around the upper bar, torch leaning tl deg at the sides.
    ! Checks every point incl. the REAL axis 6 value (with the full turns NearestTurn added)
    ! and that the wrist does not jump between neighbouring points.
    FUNC bool ArcPoints(num lean)
        prev4 := raw4;
        prev6 := raw6;
        cont6 := jtTgt.robax.rax_6;
        cont4 := jtTgt.robax.rax_4;
        FOR i FROM 1 TO 7 DO
            arcA := -90 + (i - 1) * 30;
            pr.trans := [0, 0, 0];
            IF arcPlane = 2 THEN
                ! around a bar along cage Y: arc in X-Z, torch leans forward/back (rotation about Y)
                ap{i} := Offs(tgt, (arcR + extUsed) * Sin(arcA), 0, (arcR + extUsed) * Cos(arcA));
                pr.rot := OrientZYX(0, lean * arcA / 90, sideTilt);
            ELSE
                ! around a bar along cage X: arc in Y-Z, torch leans left/right (rotation about X)
                ap{i} := Offs(tgt, 0, (arcR + extUsed) * Sin(arcA), (arcR + extUsed) * Cos(arcA));
                pr.rot := OrientZYX(0, 0, -lean * arcA / 90);
            ENDIF
            pr2 := PoseMult(pr, [[0, 0, 0], tgt.rot]);
            ap{i}.rot := NOrient(pr2.rot);
            IF NOT Reachable(ap{i}) THEN
                why := "reach p" + NumToStr(i, 0);
                RETURN FALSE;
            ENDIF
            IF NOT SafePose(jt) THEN
                why := "region p" + NumToStr(i, 0);
                RETURN FALSE;
            ENDIF
            IF Abs(jt.robax.rax_5) < SING_LIM THEN
                why := "singularity p" + NumToStr(i, 0);
                RETURN FALSE;
            ENDIF
            ! wrist flip between neighbouring points? (angle differences taken modulo 360)
            dd := WrapDiff(jt.robax.rax_4 - prev4);
            IF Abs(dd) > 60 THEN
                why := "ax4 spin p" + NumToStr(i, 0);
                RETURN FALSE;
            ENDIF
            cont4 := cont4 + dd;
            IF Abs(cont4) > AX4_LIM THEN
                why := "ax4 limit " + NumToStr(cont4, 0);
                RETURN FALSE;
            ENDIF
            dd := WrapDiff(jt.robax.rax_6 - prev6);
            IF Abs(dd) > 60 THEN
                why := "ax6 spin p" + NumToStr(i, 0);
                RETURN FALSE;
            ENDIF
            cont6 := cont6 + dd;
            IF Abs(cont6) > AX6_LIM - 3 THEN
                why := "ax6 limit " + NumToStr(cont6, 0);
                RETURN FALSE;
            ENDIF
            prev4 := jt.robax.rax_4;
            prev6 := jt.robax.rax_6;
        ENDFOR
        c1 := Offs(ap{1}, 0, 0, 30);
        c4 := Offs(ap{7}, 0, 0, 30);
        c2 := c1;
        c2.rot := tgt.rot;
        c3 := c4;
        c3.rot := tgt.rot;
        IF NOT (Reachable(c1) AND Reachable(c4) AND Reachable(c2) AND Reachable(c3)) THEN
            why := "reach above";
            RETURN FALSE;
        ENDIF
        RETURN TRUE;
    ENDFUNC

    ! difference of two angles brought into -180..180
    FUNC num WrapDiff(num d)
        VAR num r;
        r := d;
        WHILE r > 180 DO
            r := r - 360;
        ENDWHILE
        WHILE r < -180 DO
            r := r + 360;
        ENDWHILE
        RETURN r;
    ENDFUNC

    ! 4 points on a circle around the crossing (in the plane across the torch), all checked
    FUNC bool CirclePoints()
        ! horizontal circle around the crossing, STANDOFF mm above it
        c1 := Offs(tgt, CIRCLE_R, 0, STANDOFF);
        c2 := Offs(tgt, 0, CIRCLE_R, STANDOFF);
        c3 := Offs(tgt, -CIRCLE_R, 0, STANDOFF);
        c4 := Offs(tgt, 0, -CIRCLE_R, STANDOFF);
        IF NOT (Reachable(c1) AND Reachable(c2) AND Reachable(c3) AND Reachable(c4)) RETURN FALSE;
        RETURN TRUE;
    ENDFUNC

    ! Parse "[[x,y,z],[q1,q2,q3,q4]]" into tgt
    FUNC bool MakeTarget(string s)
        IF NOT StrToVal(s, p) RETURN FALSE;
        tgt := CRobT(\Tool:=tAct \WObj:=wobjCage);
        tgt.trans := p.trans;
        tgt.rot := NOrient(p.rot);
        RETURN TRUE;
    ENDFUNC

    ! Find an arm configuration for which the whole path is safe.
    FUNC bool PlanVisit()
        IF PlanConf() THEN
            raw6 := jtTgt.robax.rax_6;
            raw4 := jtTgt.robax.rax_4;
            NearestTurn jtApp;
            NearestTurn jtTgt;
            sh6 := jtTgt.robax.rax_6 - raw6;
            RETURN TRUE;
        ENDIF
        RETURN FALSE;
    ENDFUNC

    ! axis 6 can reach the same pose one full turn apart: take the one closest to where it is now
    PROC NearestTurn(INOUT jointtarget j)
        VAR jointtarget cur;
        cur := CJointT();
        WHILE j.robax.rax_6 - cur.robax.rax_6 > 180 AND j.robax.rax_6 - 360 >= -AX6_LIM DO
            j.robax.rax_6 := j.robax.rax_6 - 360;
        ENDWHILE
        WHILE cur.robax.rax_6 - j.robax.rax_6 > 180 AND j.robax.rax_6 + 360 <= AX6_LIM DO
            j.robax.rax_6 := j.robax.rax_6 + 360;
        ENDWHILE
    ENDPROC

    ! Try the current arm configuration and the alternatives; keep the valid one whose axis 4 is
    ! closest to the middle of its range (room for the torch lean, no axis-4 limit).
    FUNC bool PlanConf()
        VAR pose bp;
        VAR num a1;
        VAR num q1;
        VAR bool found := FALSE;
        VAR confdata c0;
        VAR confdata cBest;
        VAR num sBest := 999;
        c0 := tgt.robconf;
        IF TryConf(c0) THEN
            found := TRUE;
            cBest := c0;
            sBest := Abs(jtTgt.robax.rax_4);
        ENDIF
        IF sBest > 60 THEN
            bp := PoseMult(wobjCage.uframe, [tgt.trans, tgt.rot]);
            a1 := ATan2(bp.trans.y, bp.trans.x);
            IF a1 >= 0 THEN
                q1 := Trunc(a1 / 90);
            ELSE
                q1 := Trunc(a1 / 90) - 1;
            ENDIF
            ! only axis-4 quadrants -1 and 0 (= axis 4 between -90 and +90); stop at the first good one
            FOR ix FROM 0 TO 7 DO
                FOR i4 FROM -1 TO 0 DO
                    FOR i6 FROM -2 TO 1 DO
                        IF sBest > 60 THEN
                            IF TryConf([q1, i4, i6, ix]) THEN
                                IF Abs(jtTgt.robax.rax_4) < sBest THEN
                                    sBest := Abs(jtTgt.robax.rax_4);
                                    cBest := [q1, i4, i6, ix];
                                    found := TRUE;
                                ENDIF
                            ENDIF
                        ENDIF
                    ENDFOR
                ENDFOR
            ENDFOR
        ENDIF
        IF NOT found RETURN FALSE;
        IF NOT TryConf(cBest) RETURN FALSE;        ! restore tgt / jtApp / jtTgt of the best one
        IF NOT refSets{mode} THEN
            jRefs{mode} := jtApp;
            refSets{mode} := TRUE;
        ENDIF
        RETURN TRUE;
    ENDFUNC

    FUNC bool TryConf(confdata c)
        tgt.robconf := c;
        app := Offs(tgt, 0, 0, appDist);              ! approach straight from above
        IF NOT Reachable(app) RETURN FALSE;
        IF NOT SafePose(jt) RETURN FALSE;
        jtApp := jt;
        IF NOT Reachable(tgt) RETURN FALSE;
        IF NOT SafePose(jt) RETURN FALSE;
        jtTgt := jt;
        IF appDist > 0 THEN
            FOR k FROM 1 TO 4 DO
                mid := Offs(tgt, 0, 0, appDist * k / 5);
                IF NOT Reachable(mid) RETURN FALSE;
                IF NOT SafePose(jt) RETURN FALSE;
            ENDFOR
        ENDIF
        IF MaxJointDiff(jtApp, jtTgt) > MAX_JOINT_JUMP RETURN FALSE;
        IF refSets{mode} THEN
            IF PostureDiff(jRefs{mode}, jtApp) > MAX_POSTURE RETURN FALSE;
            IF jRefs{mode}.robax.rax_5 * jtApp.robax.rax_5 < 0 RETURN FALSE;
        ENDIF
        RETURN TRUE;
    ENDFUNC

    ! Working region: upper arm not leaning too far, flange well above the cage top
    FUNC bool SafePose(jointtarget j)
        IF j.robax.rax_2 > MAX_AX2 RETURN FALSE;
        fl := CalcRobT(j, tool0 \WObj:=wobjCage);
        IF fl.trans.z < CAGE_TOP + FLANGE_CLEAR RETURN FALSE;
        RETURN TRUE;
    ENDFUNC

    FUNC num PostureDiff(jointtarget a, jointtarget b)
        VAR num m := 0;
        IF Abs(a.robax.rax_3 - b.robax.rax_3) > m m := Abs(a.robax.rax_3 - b.robax.rax_3);
        IF Abs(a.robax.rax_4 - b.robax.rax_4) > m m := Abs(a.robax.rax_4 - b.robax.rax_4);
        IF Abs(a.robax.rax_5 - b.robax.rax_5) > m m := Abs(a.robax.rax_5 - b.robax.rax_5);
        IF Abs(a.robax.rax_6 - b.robax.rax_6) > m m := Abs(a.robax.rax_6 - b.robax.rax_6);
        RETURN m;
    ENDFUNC

    FUNC num MaxJointDiff(jointtarget a, jointtarget b)
        VAR num d{6};
        VAR num m := 0;
        d{1} := Abs(a.robax.rax_1 - b.robax.rax_1);
        d{2} := Abs(a.robax.rax_2 - b.robax.rax_2);
        d{3} := Abs(a.robax.rax_3 - b.robax.rax_3);
        d{4} := Abs(a.robax.rax_4 - b.robax.rax_4);
        d{5} := Abs(a.robax.rax_5 - b.robax.rax_5);
        d{6} := Abs(a.robax.rax_6 - b.robax.rax_6);
        FOR i FROM 1 TO 6 DO
            IF d{i} > m m := d{i};
        ENDFOR
        RETURN m;
    ENDFUNC

    ! TRUE if the controller can solve the inverse kinematics for the active tool
    FUNC bool Reachable(robtarget t)
        jt := CalcJointT(t, tAct \WObj:=wobjCage);
        RETURN TRUE;
    ERROR
        IF ERRNO = ERR_ROBLIMIT OR ERRNO = ERR_OUTSIDE_REACH THEN
            SkipWarn;
            RETURN FALSE;
        ENDIF
    ENDFUNC
ENDMODULE

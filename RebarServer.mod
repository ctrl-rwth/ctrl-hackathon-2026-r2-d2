MODULE RebarServer
    !=====================================================================
    ! Socket server: Python sends targets, robot moves.   (v4: camera look + weld circle)
    !
    ! Protocol (one message -> one reply, ASCII, max 80 chars):
    !   "P"              ping                                  -> "OK"
    !   "W;<pose>"       set cage frame (wobjCage.uframe)       -> "OK"
    !   "T;<pose>"       set camera tool frame (tCam.tframe)    -> "OK"
    !   "R;<pose>"       torch can visit this crossing safely?  -> "YES" / "NO"
    !   "V;<pose>"       torch: approach, touch, retract        -> "DONE" / "NO"
    !   "O;<pose>"       torch: approach, CIRCLE around crossing, retract -> "DONE" / "NO"
    !   "K;<pose>"       move camera (tCam) to look pose        -> "DONE" / "NO"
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
    CONST string SERVER_IP := "127.0.0.1";
    CONST num SERVER_PORT := 1025;

    ! Torch TCP - ESTIMATE from the photo (350 mm out, 120 mm off-centre, ~25 deg neck).
    ! >>> Replace with the values from the 4-point TCP calibration on the real robot. <<<
    PERS tooldata tTorch := [TRUE,[[120,0,350],[0.97630,0,-0.21644,0]],[2.0,[40,0,150],[1,0,0,0],0,0,0]];
    ! Camera "look point" tool - set by Python (step5b) with "T". Same payload as the torch.
    PERS tooldata tCam := [TRUE,[[0,0,300],[1,0,0,0]],[2.0,[40,0,150],[1,0,0,0],0,0,0]];
    ! Tool used by the current command (copy of tTorch or tCam)
    PERS tooldata tAct := [TRUE,[[0,0,300],[1,0,0,0]],[2.0,[40,0,150],[1,0,0,0],0,0,0]];

    ! Cage coordinate system (corner of the cage = PXML origin). Python sets it with "W".
    PERS wobjdata wobjCage := [FALSE,TRUE,"",[[250,0,-168],[1,0,0,0]],[[0,0,0],[1,0,0,0]]];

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
    CONST num LIFT := 80;           ! mm, straight-up lift before moving to the next target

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
    VAR num mode := 1;              ! 1 = torch, 2 = camera (separate reference postures)
    VAR jointtarget jRefs{2};
    VAR bool refSets{2} := [FALSE, FALSE];

    PROC RebarMain()
        ConfL\Off;
        ConfJ\Off;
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
                    LiftAndGo jtApp;
                    MoveL tgt, v50, fine, tAct \WObj:=wobjCage;
                    WaitTime DWELL;
                    MoveL app, v100, fine, tAct \WObj:=wobjCage;
                    SocketSend client \Str:="DONE";
                ELSE
                    ! weld circle around the crossing, STANDOFF mm back from the contact point
                    IF NOT CirclePoints() THEN
                        SocketSend client \Str:="NO";
                    ELSE
                        LiftAndGo jtApp;
                        MoveL c1, v50, fine, tAct \WObj:=wobjCage;
                        MoveC c2, c3, v10, z1, tAct \WObj:=wobjCage;
                        MoveC c4, c1, v10, fine, tAct \WObj:=wobjCage;
                        MoveL app, v100, fine, tAct \WObj:=wobjCage;
                        SocketSend client \Str:="DONE";
                    ENDIF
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
                    LiftAndGo jtTgt;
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
    PROC LiftAndGo(jointtarget j)
        mid := CRobT(\Tool:=tAct \WObj:=wobjCage);
        mid.trans.z := mid.trans.z + LIFT;
        IF Reachable(mid) MoveL mid, v100, fine, tAct \WObj:=wobjCage;
        MoveAbsJ j, v100, fine, tAct;
    ENDPROC

    ! 4 points on a circle around the crossing (in the plane across the torch), all checked
    FUNC bool CirclePoints()
        c1 := RelTool(tgt, CIRCLE_R, 0, -STANDOFF);
        c2 := RelTool(tgt, 0, CIRCLE_R, -STANDOFF);
        c3 := RelTool(tgt, -CIRCLE_R, 0, -STANDOFF);
        c4 := RelTool(tgt, 0, -CIRCLE_R, -STANDOFF);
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
        VAR pose bp;
        VAR num a1;
        VAR num q1;
        IF TryConf(tgt.robconf) RETURN TRUE;
        bp := PoseMult(wobjCage.uframe, [tgt.trans, tgt.rot]);
        a1 := ATan2(bp.trans.y, bp.trans.x);
        IF a1 >= 0 THEN
            q1 := Trunc(a1 / 90);
        ELSE
            q1 := Trunc(a1 / 90) - 1;
        ENDIF
        FOR ix FROM 0 TO 7 DO
            FOR i4 FROM -1 TO 0 DO
                FOR i6 FROM -1 TO 0 DO
                    IF TryConf([q1, i4, i6, ix]) RETURN TRUE;
                ENDFOR
            ENDFOR
        ENDFOR
        RETURN FALSE;
    ENDFUNC

    FUNC bool TryConf(confdata c)
        tgt.robconf := c;
        app := RelTool(tgt, 0, 0, -appDist);
        IF NOT Reachable(app) RETURN FALSE;
        IF NOT SafePose(jt) RETURN FALSE;
        jtApp := jt;
        IF NOT Reachable(tgt) RETURN FALSE;
        IF NOT SafePose(jt) RETURN FALSE;
        jtTgt := jt;
        IF appDist > 0 THEN
            FOR k FROM 1 TO 4 DO
                mid := RelTool(tgt, 0, 0, -appDist * k / 5);
                IF NOT Reachable(mid) RETURN FALSE;
                IF NOT SafePose(jt) RETURN FALSE;
            ENDFOR
        ENDIF
        IF MaxJointDiff(jtApp, jtTgt) > MAX_JOINT_JUMP RETURN FALSE;
        IF refSets{mode} THEN
            IF PostureDiff(jRefs{mode}, jtApp) > MAX_POSTURE RETURN FALSE;
            IF jRefs{mode}.robax.rax_5 * jtApp.robax.rax_5 < 0 RETURN FALSE;
        ELSE
            jRefs{mode} := jtApp;
            refSets{mode} := TRUE;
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

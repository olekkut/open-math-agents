"""Certified enclosure for shastry-sutherland-dimer-phase-boundary.

Rigorous exact-integer and certified-interval enclosure of the dimer-phase boundary
    g_d = sup { g >= 0 : e_0(g) = -3/8 }
for the 2D spin-1/2 Shastry-Sutherland Heisenberg antiferromagnet
    H(g) = sum_{dimers} S_i . S_j + g * sum_{sq} S_i . S_j.

Result: g_d in [0.635, 0.69246]  (exact rationals [127/200, 34623/50000]).

Lower bound (g_d >= 0.635):
  Exact p4g zero-sum cluster decomposition on the 14-site 7-dimer cluster 7d_T
  with 3 generating p4g overlap pairs (two 10-site / 5-dimer overlaps and one
  8-site pinwheel 90-degree rotation). All 15 SU(2) x Z_2 irreps of (C^2)^14
  are checked in exact arbitrary-precision integer arithmetic using exact integer
  Rumer highest-weight bases and exact integer shifted Cholesky + Gershgorin
  strict diagonal dominance (no floating-point trust).

Upper bound (g_d <= 0.69246):
  Variational energy proof e_0(0.69246) < -3/8 using decoupled H = 4 horizontal
  SU(2)-invariant right-canonical MPS strips (chi = 60, j in {0,1,2} with
  multiplicities (10, 10, 4)) coupled across every other full seam plaquette by
  an exact rational SU(2)-invariant orthogonal 4-site Cayley gate U_4 (zero
  two-gate bonds). Exact integer verification of rho_0 > 0, Tr(rho_0) = 1,
  isometry defect eps_V, 8-site fixed-point defect delta_fp, and certified
  30-digit integer-interval evaluation of all 44 strip correlations combined
  with finite-segment CPTP telescoping (L = 10^6 cells per segment).

Pure Python 3 standard library only; zero external dependencies; deterministic.
"""
import base64
import json
import math
import struct
import sys
import time
import zlib
from fractions import Fraction
from operator import mul

LOW_G = Fraction(635, 1000)          # 0.635 = 127/200
HIGH_G = Fraction(69246, 100000)     # 0.69246 = 34623/50000

D_LOW = 10_000_000
L_ALL = 2520
Q_UP = 10**14
Q_U = 10**7
S_IV = 10**30

LOW_PAYLOAD_B85 = (
    "c-m~81CShT)bCGs&my+%jcwbuZQHh;jcwZ-I~&{C*vW>QWVg@#J@4eJ`tGfps;-{)^Bnv!Gdp?uQ&spkLcQz%`8S2_7A!Md)u;c@vH#h=$+`mT"
    "Q~Liu=YQWbrX|wD`ghFnE){%4TFC$XF9-W`{IBb_`-$9Tdp)lUas7PO(b+cRE5_@>ETee6gk=%SX~w&n^%~Z7Sa)IB%Q-Vy>akp5slk$jdsSi?"
    "&GDuzxmjkjzavXRUYF+jg}jb1*R#y!bw$>Hx#l&m=khu;OTb^%vTQFf=h`9{IDVM@tyyB2^Zv!DBuiVC{M@$}>$2Q973<w>AK;p=EN9JpxJMYT"
    "I}?XYEN3}x=2wVg=Go;qo{sH1TtAQP>MZ^&DcK*5^(11N)>mX0=cMDB+TmQ!v1k9r|D2_-i6#58@j5lHoBxZ+OSb>~i)CcCPnv5?JXjvG^kU)m"
    "GMOa>&q~EQzIfN>J`LDs>Y*~rK$etj`|zA&yw1t%^sJkBM10xTlI{C!n;6evv45+UXHNMUKrGe+smnyneI8542yZPOW<8kgXw2yzuT!$_&-N-7"
    "hu7P=Pa@XJu_G)^SZ=fZhI_4Hy@_Wu<=l#4Y;)QXmN&d+NYeSM>aKq|>Hb}H3*)%Nx%t`7=X&#3kK?A+Td`DPDaVrZ-#Rzvn7aMIIp19G@yM>X"
    "KeDraz;eR%9=pwwneohIeTemA)_r;2UDp0wSMiT`E;|`pGWIRzo~zlHi1kK}_ah0WX2M94>Ce9`G1&i##bRmC_CqH1hB&XHe?r-g#Qk3Lthns^"
    "z`7;(3S`;L(u#A#V~Q;2^?R=G#l5dmdntImisju8#?SUK;*#9NmHW+QY>l~B5X)3v&*hq(oO_>RHCXzvObhp3Ux90rvTb^!Gvm1NFPC-Mj%w;c"
    "z4M;LIlbB6jKMZ$JA`AC*|(Etd@?n}QippkXa5iOe`U$Xc?XEitRLRF*Jb^Nd&K8h0`{Bhw}p9oFE96<MQ<!*JPX-2bsfn4(z4BNY0J3{S!Qu8"
    "tv|IK8+>5fm)9FvW;2dooVSs6FtxOV>%M+bP0u;a*k6en8tU<4+bp*I{`H6Hr9O<gEB9^5^B!{keN&q(0qkqe_CVHgIF>-Yb@YgRmpI;(=R{)r"
    "Bsi0ceQE!CV{2;26YiaViQis~I^%k4z8(A5v7MOZ7yI_GWcfEQhov)1Hnxkg?$45u*V7qe5nfL)n84z)uN~_G<~e3O+&8(YY3^Ntb$OPfj3t!o"
    "Hvje3wwcp!Vm><D+b6jry!}~$?FO88k$uTn8oAzFMP=D$0M?9wbsWxlV*1bE9P1{g7ua{4^;VYO+^5#RI(Wu2ld!H%Zb{RB^^%Nz4gPv#S&e7B"
    "<DL_Fec~U6-(ugKe{(kdYVIA#x(w@#?5oA=NvzwjzUF$*U(fbO)-PCZFk|NRa8m=UOPJX6jA6vzW!?sQ%Kw5hS=V8I7tV>xdXK>>Q;(cb*YGN1"
    "tUwK!dXH>)lKqu<y_aQ)89(a<tdFrCZ~BjW=VE=4+V0GCO*sENue;EXrsquU87$rKkMB<YTSsvHYt~;}FE>W#oS!V+4VRes8g3FVE?4KAAohi_"
    "3}n1v2KP8Ai+XG02ss(R+SJg^c;tkJIYU1Uqt=VEf1Bxh&RNU&?yL9ulWgybCgSjbNW2cE8Me_B3%G7L=fz-Oe4eqL*XNkyL0$*2FB;o*NNTX{"
    "<?93B-7@xH=XDyErM%9^bC2?j>MY-Rb`|z_1H(*yQ_zDZUoU;Un!)tm3bsFSzd#mqegV#ZZ}5=U=Quuv{$9)a75mF_PC=G@T;J;-cAI+r!kml6"
    "6)~LMj%O_5_?9T%XWix6K_(XLAIM^K!Ew&p&%82n-AVRU<(|bk?-tMK&AJ=gySbJS$v2}>3^seb*ff=Uz2KY#EQ49<SYA#)^pEFXlA|mpHaw#f"
    "=l17yR?C~u7@TvNeGUHgX;!0EICh)G^ma3&>v&!8AO0?68OwG3O-y;dsWqda9x{hG+-nNQvKY>0ImPizJae<_#idppJ7;v2!E@7}+^ZS)Y0ADm"
    "yq?B2*VvxJb(T4Y>t50$6Ih=%&*7Lud@j0Py_C|-iG6{@HY=~saD8UB*K>UnUdK0c<#keyKO^?$9=+M$o@aF@heNog95*s}X*Ak(mRQtWGWNyf"
    "8B;m8wW%leed3xB?zN5Wp44O<>Zf0rcMb+qBe;J#?)TN;_P@C8=N@<ddhs!e!EO@+=DkC`S|MS$S36$&<;A`$?90Tm)YOp~tHC$%<}%#%YLHkg"
    "^H}zAt<hJ8<FoMEXwld_Yb)n1W8YiWUH`pq%NR|(ZV^+XV~<;2{dS)1m6lhxKH(lEIp+@R4_tSd*DaZE5?;44^~^FkvB)L%H>C)FnA#zR9f{F?"
    "mhK!+;_IymgW;y1O`n-(r($`Vi+VLWDg!!?zNi2oKX<%~8OKLr8kPH92UO~CKf`U+Id_7;_da!48nP^7j<*e;u+%2*jo24J{92ki`}e$wtmkw5"
    "SPnb`V_im|o<gi?x$h{jupZ;g#C?+f@#>QcCPona1zzW3EO{BzJ%ddwXIV0G{S@|f4fkUHQkHn(Uf;3M&+CUSa{L){-^_STz0d!KM&$mDna^~i"
    "O^imOM!s-A!!b|T*MV`oGd*i~i{r03X0+EO*6r9%!*d^SPHDzu{76ml;>95G_SYnyMTjI9n)M6MibH^>Gp-vv-(YSdYBU+wdbsAO!Lq1cTnsny"
    "A`VlD!RKdq8IIRCe9kpPjptyg%ss1dZUx4dhqck0W}N$p`BaX5<i3v4gX~Yty}x3v&N0Y^U5N+AVGlU|iEV2e*hCR7;rJwu-3viaK=5Ay--y=a"
    "Dmj|B1U;3Bew_q1v?HIj(TXH76eCsuqTkeo9?gdC{|KkCo{MRC*pInEW*71@rexH<;VR5Ucnazq(^AUUl7X0y-Uke6S+e5^J>7>qyo8^)$Mr4T"
    "<EqHW&)~;K@Zy*y%^<n6Ex{oGatr5{KtQxwMBOs>c%1VagBC(D_82dczlX?U&MOFk&3i+v%2Rtq7z>TI6w%Rv#O%l|@+TI#h0BIAz_e+>J8Ixh"
    "dwd@ao1c4aVY~@wyy65qDzS*fv4@;Di}5AlbsvKMz9;j@&+%@Ia|3e>5?Kt9q)CLv9L@PO<<nqv6y|I&<}w;U(H8>#N!(pxI43D_&BwENUf?RY"
    "e-wQ?44f`$Nz(|ldPeYI9-0nv{si$q!$965C&P(j?WM#Y0=!EtZKY0*5bMGe=>%etIJG4;xAMG%mUPZwOZC~7v^c}u%UBXXj4RP0i9Znj5|(_&"
    "cusF%OG=9OHA{`D<cu6IW{xf1F@KD4f6U*-9dIknK9o6@oyI*j;nM)dp>M&V;_yQy#!KCItIoLC{!m(EHNAV1xTht4S?Pn97?aG@#lEWCi{%xy"
    "ekVIPN(^^$&T{5;fH^;-hSKq@+GFS;fFzJ}N|NvDalsc%K&oJRa54IaT;<_-DQYJb*L`Hp@fdR*YPmGWA`pjhnD0GucnTw&6cN-NA}z}JMj%r5"
    "l8dNwM5dD~_aQjNSc9pDz8L9pEZxAVtjur!W9plp+D{L^XN)&{<CkW0EzhaA9KEpLk~&A}GmJ&9CG^?}I1jScR+gl_i>}RN%V(2Y`s*d8+C%O;"
    "5u1R5#3%tVA3;tr8$ryo7$zw`0_MSO@a>LjPI~svXSgUc@y(5Itc-Vp->zT|PF4d?=*b)q*Asws0fIfrIP~mdFqS;bf~fu=0``%cE8yLB$Ra=Z"
    "my@2ZL9W_zZ83CUUVv{0J(&n&ZE89dF$ifvogZ;E2j_fR#<@wzGq~{XjjOQ{&)KQl6?fsdO{#eqpCPM^kfehM$ley*;JE=9=jFV9$^B=5O?eKX"
    "gQ?f=2>ScvyE%B5m;SiLv7HFt_AT%~jJq8s_yoq~RsgXj*Rc@8+j;h9@)WWkoj`5wUx%iEa5Ez=|B~l2rsmjx91(PYd~K&cHxT1cfVCg}*b=^p"
    "{aj=_{qglIH4_Lf^US4On+D!nURd=ig#HWC3Ajvbd#OGpKQ9m<)*w6x!eKQ8*AY>EB%!HMJS$|^7aTmXS+x|;Xpd0oyNjMVfJcE><I=bDc^v{l"
    "L`N_-19uwHdvWOFM2scmG1`=K8XX2-z>UVSEGbc+o`!=@6W;>hSyuAU4a}K_U~C@Uk|R6e9mHB2dbKCKFob)3NKKr;jpFpeOLDgbTswr|NlVWa"
    "XFH6sq(f9SMhJbaYRR0~wroMz4Sa0LN5tsj^ITWol8qHDnb6OYN2M(pIm3|%VwV_PYMIxPg<y3na&ToIeMN7^0(Vo;Pf5Yni-^#%X)K9f-ICYm"
    "@LAN_9B_7MDRNER*MU=`(I~mWvg3%u&){}C@;{lLn{x{d#$3Y~!*Ke&iFt317^VkL>ynpJ^ln`E<0AOEl$=JZYw8s(31$}L`B&-3l!+|~Vvc*M"
    "kD9S9sYK2$P@_4{lQUvAl^XY@?u)=1x2fd;@YYpgUYv2YqCVfCL2B+M51cm>9xcfDqthSp;j^DS^ElWtkn4NG{cqvwboAN|@Tfe(JFFKm0$0-{"
    "wIuy|aO5fchl%Qn{^+&XlDLsA$wW?{?X~3ZcU$_=6VJe%X>e*hu+SHrtdqx*HRNn380(K1KSZzBA-~ngYd1J(E@t8eSdaqabei}Lpw>PiM8Cjs"
    "gW;{*_s|94)N-)y3}Sj0LU#={8i(`W6T5h(PB6#=x#lIkIt>2L24^RSf7XD>E$M;FVDU%#xdgqp8f`F+dWt%pxH8r`)Wb3`?#gibc&(S~<`B!&"
    ";MwIwmJIWOqv_j&ov0fO*b8v;?IUoT7|mLamixrLnOAZ8$rpS{(V3b!sCxD=y~KR_qIWjY*Mq?5e4$`dIZKA~yp|ZU$C##o?zZeA=Ti{%nUmR4"
    "q?j!+CR3~19VrRsHW>-7qZ#ITESYKe2FyB+@rVrno*^G=nEMXKGv_y4`IR~Xn-*`ySD&HB!N!po%Nng!{coy{0~6AWM03IEiNVhUNzwa#z`3uk"
    "md}pfr#3tKtJ>{VpTWUn>F)=t@F>K!D|%xKG5!k=jqA$(A?P@G>U{ACZAC4$pg-o9bTtiqFn4~0mZZNbQ@>%`@Z;%OFnV#xK~{R^V4$l;=bsF6"
    "br3l@g+|K(KFy;R?yg1Gl8X#qT-^wMJR|4jsmc9Dx7Ji$HN@4x#?<;))e+Q6O}OwYJd={+5%A2!q2Om0_=$c?y%NuWv1mfhW0RY#VAV3}IMHh~"
    "A~@{}-w&jg+O@DGCiPZ|K8PCAl8W^37q~7)0cs+n>TfjP8?Yt_etHRZw+27EQIoqOgPHVxatu<Ar>=$uyIPRgR2=JSe`>Q&gsaz?*Zy>9uQ-ey"
    ">>duDW_duK65_uw7Zs@0+Qh%Cd2e)<C8q|0MdYXQDC(15KN#7TjpU*z_?neookBhMfp>Yx`A}-AFM22={goUXt4AH~2gj$-H+8|CHQ?tcax)IR"
    "N(^S^BZuG7_mSxJ)vSwwx9h0&NewKi^45~VXsP%OElKjqmIlPkKM}QvsXaE<mXNr%T$|$~jnNkC(Igi+|Ib-VilSfF(I=(Q4bA?dHyFbu`aT9c"
    "-y0qF6wrH*dFiuL^%6bXkN!9h2K6EqU&wE2`m{N?@tORjMGyR*g6F%W`jh=J(bF|~RsdtI2!221*?+);!<=82c~t{93&M*_$aydNAUgVPFXxXX"
    "Z&6m$X9;Y1Mot5$yST*gJ#}^$jdB&;GM@Tevr_eWT}$pCv7{Y%^@e*51zRh@lbflB*63}&*XUX1Rsus}?FXkWs@5mI*{Qup<YAh553_?vA+&35"
    "YOC!`O9s#*1IVB0`<v*QI`_CwZ(B-JlXJdVavNT+&Gm!9`KI*v3$T0=hIb6uIO7TWhxxUEA9AA84z55$e#A==o4q_cDfRRqn(+ekFMTzD{<#8w"
    "r=ceEGS1g2Rpak-^$juXna|Z%^Ie?`cf?%dYR@aK9%f8`cB#&ajYdG%6m?yFIfnZbqaR<mdITNjp|5=l{ME+rbHb<*8YzJ#dC;+ysd0<?{y7uR"
    "ca2^}Yxxfirzh#9g06mq?{a0qAJwL(lc~1&?&|%5%<Gt|1&CP>>Y%`Aw9r*>vy!WGebI0;$Vo@8r^i;N1E28^uNl``FmWq!sF=@^?6X|;D@4uw"
    "b#)t@x4`&#&a1{f?-HYX(ZQwumP9;7qY<l5Hodk-HI!UuB2E$1S&gNx#tL!u9q~$luG9EnTryV|5tH}%!NIAnPKSryVLD@AehaUO(5WvY^g-PS"
    "9S(*T&+Y2M<X~$C7PO<$hGoIZF0;{3ey)~7$3@}V{h3@n&$?YNOICupo{P4eB%URx`2e_b?`p6cpZBzsB|G8xNN`S1uy7XqVpTUeP_6nB?aN%g"
    "f=xlx<PhRK6F-71lsVvq3m(qlUQxqE?$Cda_gNC>t0iCPkF;AXS^C13EMRZaW40t8Y0K6iOSaO}_saRoVYHU-7yMs*TlzNTne@MIAa>MupjZ+G"
    "4KfQaIhFosx*2WbXGwSiJi;3C=I7N%d+-X2W-)hq*k)eu@n-Sh^4<8(Lg0LiV#J2Im&C6m4H5A{3%>!^iqRKu;KgUm=MQ~Z&wTEOE~$hL8Or(D"
    "!NVHlJX(fuP4vLkXlS}ma98>XuD%`aYG3N=+ZJjtN`yWu0-sfj(6y;uEkQlZy6I}Q!>)FL#~wGM&L>4^Sv*W^8njeh#!37-<|J27BJ_ig>Zq9D"
    "cV~JcwyV1<s20vo{+qkHhCX;Q)73+{BJ>e+iP_<=2HyOuhw-;d=DK<z9`hqUryIKZtscGrJo0BAl`FcMX$19yCV2hP)u+^E^ek}Na#v@;r@qw5"
    "^#!h0E#T_C#HwwNy80cyH1DsLujy)?J`p;GUR@X(u9aGbYZdNOY*~c%>&dw28{dAeUfkj82Ws`CAN&&-q45W+{%GTBw<{4kg8d`ttub>fnL*!X"
    "fuEv-N%_g&GI*ptHRxowB^&j-22Nf3jk;<`T!_tyBO)7#=OXx`2N-f@GCX|)e86`{MW?MK_oMJ#1L5|Ha7V#4_>V!htRg=R;H-vd#b@TTW$HOs"
    "m?OLC&C$ng`NgqBc>B3IENOrb{|rubC5KVb-J8%7zwt{!_@MUif<p~7dt%87u5Cr!nxs+P*phu7>S(&F&8W-Pmt1X#X4(G`JYDB%=4%nUi29!w"
    "BSN$6a&;edK2TiEKz!@BxAA}A^)^>WPoSQcxq1xklaQJ`SH;!#QB|vawj?RqIK<zp+rQ&6T;`h(+~0~eufTREcr@6&kHcK&Gnb|C{T{IUH99aD"
    "9kQ40Rd8!T)(h18S^Em+bdowc%>3#aU$>C^PsB^XQx(zDdFi!-jH4hP=_>11<mlIGas!_ngMU6xwd89`ORmC6i_yv_skez>SP1+b`V7p3Ur&Gw"
    "TgYi)JZ5_I?Jo0~EjnN{8nFdlt!fImm2uUkzcZ9aFEQrE;Qlq%=5v~UB`x`I1N{WIrswsR<dzHqcNXBQ{P3HF@vUpoz^&<32h5yD?)S~|en(*^"
    "b#)0H@`uSbgzx9mXZaXo7|$yV$36tN%D_=Y8RvMs(8caNryV+k*p^^iG2ymqjAK8wR2^RaOAM|Mn=kNrhVAGBeC|PX-DGl;g86I%%RYd2$*G3`"
    "w9~UgmK?-?l?QWjQtL0#0xn}2Nu6b3uG#i7KH?aUd1T-|iZ=huwK2ffB0M`A8oDkys6*XdL>sMSjK|P-U+G!%d1pEB%r)<Mepii@9q&f0r@_q|"
    "xPCZ!HJ^*$B-X9ygZ$`}3h0i_&3Qg!oWe7Ileava{~L~|?Q7oKKnvjm&ViNH=i^=Ix!U00eQK&4MY9(SDF*)~;CZXi?>mWQYM%cI&JQ(y18+JB"
    "4c-QCatWPep*Q|iu%uHGFcnYNcaBI^uCE5K_}~Llmqo|X!)?e{Ht>2q_vt~rN738I;g8YikJjcsanOAI@S)UJHDaC%eOwUT*OhVZSVy0czpeDe"
    "l<lfRm~TwxItCrrXa-|Mi{9iJm-edu_dSYg;A|z;LY)6T8k%GR9*jO%366awM;%zMk?SFhr4acngibAk-fuI7+~aXm{1iEYHas2Al6+(E@zi<}"
    "aN-KR8+DOtI%2RFJ^AG=d{4Z8O(wV0Kwsh%!Cc<-r>{SY9Jm3m;^#;8u;g$#xbLDRP1qms&XT=ojpw;7xzW~=&SxySc9|M|U`uX%Pt&Tzo8y<j"
    "!o9>|S077aY=pn2Sn`lq2akfA&>lZ{erkO09{4^PJ--hPJ#sw0mbpg4b05a5@5HMnBVOZ}^HuYCD?OSV&dfz^hLDpnc;P1#y`SMfAM1Tjqv8en"
    "jGpR;9-WUbnMq96v;7=BHI<meJ}q(<EGcmde6l%~o?OD?H{r|P=#~cL@jjkqIdhs%AI+x^S5Zf;czzdj=1gkP|1dR=PfJFR^~`L^hDDZqW-hnE"
    "(;iFE!1&dCU_q6dmh}HY%~!MJ+b3I|<0I!0<J1?4JHEH?c!MeUdipLXE7}kZ^O>Hic1@%#&u)S5YRH_g(@zz8v2bl;dOt6GQkOA(rHAr^uPb?8"
    "7V2_6TIUx0f6u&s_=y-aCCA{;)I;<TeVquun+@ICpZfcW<~h)byquw4iO1Qt=ws&X6T{WGc&lURp9W~*pT<L?ol8wZ>Y?WggD;E0G4o#NJ@S+i"
    "9JRp7{%OH&{MHY~@|gLQ7zc*p&EAoxjJ~!^fRExb_OCqevH6@onEs`%f+{lR_aYCN>w@FxR`Y!>`syXRdk^y)OFp6=z}LcwgYYJ!$?rgFt736W"
    "HlumEANGEx-kD?jCZoG~<|VMW`DIr_X1ltT+S!Z;K8-%lVZLvY!PTR^(HQjkadhj?Rj%fOf7;@g`oX2A!Gy!$?>oGIa^ko%D|%|btBszbL%v36"
    "f!wytM;l!yUv(Kv$WYbNoc{`J3_VT^(NLqgt`=Uk!Xxkd-iy#o$M(>-8Ei?PjJ_-buEe*bkgp?KsG-SAY)OshOLQLYxG%EfI$9BZ>wDUfApB`E"
    "uxBUnX%~fFtO)+RwdDxo8DEi}!>>L!UrJkJNqX)(;F2X-(Nk%_g(_SdIt@+N7pyw%Y7z6<SbwmPyq2V2vZ1AxJt1cJg<^PzeTb;X^rwS<ss)}#"
    "18bv!OP32<G82yI2Nrw;lV_uS??mO1N6|)bZoKrid|+Rl5w=vKw%gFVF)tAtw8*r^mdq={oWZK+;B<QY{3x*PEd1qgjRmeuqesT>vWbHuCq~=y"
    "7TrA^G5-k+-ZI&iG{bGlJJFI!S8QpY!&lm>NNnO*46PnLk0pb_ye{aZ{%C`nKj=kze;KcHldE9PNk>nfoQGzCr;g(-<Dkdu<9BM)Ym4EpVqikV"
    "KK%D2?n{sU#8)lCpUtL*SJDS9ZgW09c4{+A7SdBg!1MC>jy&|!Y<zwZ7rzb%T*fz)L6@v0Pv6ty*}(3DbMd%ERYUMT@8I)T<5cHTkL}R|^{9)k"
    ">(R#WW<m7AAYxr)1o%iTe*xpVE(Z@gS`q-4m2O~3Rdj!2YW*<17yzDo@S@AnpwEg>TdUBv-0wcM9AysLndj~U%hxcjN8tN)`ZJJq2DH&q;<tag"
    "YN~zA5nRZ^u^$^$uQtL9Qv=V6^E~bs*oB%OgkHt3J}QY1edlVDpRVp9cNq`j&(QUm!JO{{;ZAt<GFX$ExSqpXS7Uwqv#aUx!I{uDYq|Ga_-H!E"
    "%9`(5f&b^wB%{IXUc>O^?^XL;24lev-(Fr0O-@flzDmxhrEh_@91XL@ZexiLMxl8<=JlMscd=yAH(L&HP0RF-bcaL>o6iTx!y0t#Q1kg2ek=~X"
    "S_GW_!~Q@pp(=fHZ;~bFTG=v(=k6!xP0=>-!I{Ts`*bVeX7Ii!vHVyAEdyufrSEgUp<m*lTbH=ngJUIQTXGgJ(u^Ln;Dlh}77veK11<50dg{VF"
    "a>Zgy@b?trS0u76E#T3;jO#vJd6Al&PjAG53ue+=YtdC<aNs69U^_T#%NXVkS1e^Lx8bt2?a*w@-6xYJz3~E9(HueWY2gygi+B|nZpqZ4wrq!|"
    "j>G#S@>_BMt(OO`?}~@~faXjC_TC<5-b+LO#Ki03bxx$UWC^;d6*_4kHL;5t9}Krx@Zxq1b1dTf5x#Gae)XX~!_j#G9AAvr98=knl3-pQus=7w"
    "IFtT5#CYSwod@8EX!PPKa6b*_)Fmz*2ji{4Dr+O&=oq*Q&QHS!cW#2uM2C$0g1$z#M4~S~g8%)usSbdfJ>d6mxM?~V(iE<_M2~Ld9)*e1XE5yp"
    "HC%;fzTWQY;#;orD5>9BwK-V!9gPuiin=pAj|X}S_YEM{1I%Y1%)1CWG8g$@0Y<Im+3Vn{m}r9)OVC~DvKiocb)IMA6@&3Ft!lzg=(g14>;}&o"
    "=b+!vkWEgydNVJ51pfYEZoPT#PV~PEmI^%inER%vqWZKqy+@2L^W3axk&!(6V;%43;uXP_E$H6;Xzq6B$tjp@!+EpeimhnlirLU*<Sh+7b_9Gc"
    "!+p}DM~{&6>Eyf<p7k5vt39zFNz4kEW6aBkK70$F+~uC@;#x8S>|RMuhN5R`zy~cN&^>6!6m6(KYVI4ou!341hJILphHF5tRsw4tl6Ui6s_t;x"
    "wz=j#bNB;Xc><nZ=?Uh6Y36;v=`4-VMVav>d+$*n%=0I;pN{KJ(C0_1;xpjP>Ip0vosoKG%saTZhaBYwdruJaPw40>=(ITao~86i8T$C!Yp{~o"
    "#AKO;CV7On+d@8n(Wi6K4g<TRQSnk$iDztb-DQ>cJ-y{m(KN(rDt$B!O?VIOU33c?2z_O~`*rja`2lz55z{G*qdXYBj(+Jwj#7Z#-O+$XV<jg4"
    "=6kil)NE?vdJ`}59{rUKEmDl@E`!&Nh|jecmShKyE6{hvh_f#-?0~-5LkwHtC;Rc7a>Q%_y&2VfmjFBr48)@zB?jo5bl_#X43;?LD%As)L2&Is"
    "#xaZg&PHS6tAmNj9rUaDtaNd2^gcd*DE-r)7&&;yFO03%XiKhxU;TDj((IHa&+yR!;9zU8>z2PIPw0dD@ZxEF^awQQee_;FJaHDh*f=;NfE@3|"
    "2ks)y{*mDn`uqdqEk|C%=+FHvR8P=*)4;4oc&C))eED6G)y*v_Ud572VAFQA>uAQ>r#-Q!KDP3Vl=N{hoHZGrxsn>p1o!z2wPXkJxNr=v`esS4"
    "L}&+|`QU^|<}kc8br#4tuTf8RThg;<sX6@NIyh(_wLTFImks=UcH5FK)X=DswrnPzQ{cEVVABQgDjoIR)x4(w)&##KZfM_K`@tS^S%;X#hodvJ"
    "MYB;4iFn2jaA`TY{q)V%Cq;M;`v(QM`hAG%N;GSDkZO5i8AhDk+SD<+G#Gvx%{51dna?ZeS;q1nKjWZ{l7OX;!Iq3hfAhLzJ@hSjwi_>&66_sI"
    "ZF~gR_kcZr@ch>Yd2975=l%eHi`8O3<KF<^u0+E<r-n|Tk@w@l(-XUF^j0MJ#rVbK<Rp~w22;cD!27i1E*E%vfqMN*o!rjgjYC0jDH<62m^vB<"
    "PR;kj=f8uqsDT~^$Iuz(`+(2D(Au064=-O9Pwz6OGhps$@^!rsSi|`HfLHQ^^T|gfxMDct38k)cf-y0fa}Yflj-HJ`OGSYn({p`sJk1w$`vkP1"
    "`Mz~eaHk7AK9o5=;$DL<!ViI}IXFKDnDCe!W;lh`q^{%B=l9^V7hqR;`gIBS>PFm3vK<X9iJ*3);c;#;-dFVJ2(X~LdH;s~a~Q)x>VFYq>P8PF"
    ";aM@^gZY@0TnEuw%yR}j9*%D=g|D4=9sFZ{wZMt7;Lk^%8yD@ipE$)pOI9bpBe<qA_|uyEBx61s&=)p7ZV8&ACtOyEB{_BPgWem8@5pPuyxAT7"
    "HJaKY=Y8=UE-|<@08e24o(69m!hO>}fisAGan>_Nz-!dRI^uMmo*VfR%}4yw5VH;Vkw@h60?$Z&4R2yTvt%sAsmo2P&1aAJ7izNvnr;t#R(yx|"
    "yDRaCMLy#97_7a5kC{)5e&3+Rh{GA`^)Q551HJNs`W(i&rKrKn;9@ZO{ef=mO5Cr4wIO)&SibZkJ?C`6_i^nA^pBm1@laE*I?yvW&{6b540tUy"
    "wbvTnTLlh3r6zOb!?WQR!|*ERyY*c-Zzuh*ka}{!-iq|-eekW7`A#IYnw~f|x8XK;I~}!p6TVCQg4%_j)1w!fk5T<ajE})n6X>Ow#3(KGafQCA"
    "O#T{Ew`ctEjPPaQCnAaO&?BiV*-cNi!iPO>ZAskemUP9>WJ?3Cz~{@rm~UJg9bC?PLnL7ZTdJUY7L$u?To(__s|+@Eyk^Pc)Rt6&vrDzIWEC}5"
    "13g>)7xgpWl4^`24tVTGU8Tau^<}vUw|_*_6*Za`@6id*myG)SX}-IJ@96UoEXO0-oNH6Nr{L+7U}#*pwB;yE65%1s7qz52e2~!aA>(Tu&yv6J"
    "tq0w;`iCuR*TEs3(W}!P>AcmJ$~o{;32Z6G{L{f(TW{NPvbrNDyIRt)v?I?M{{*x}GxYeJ^=RHuIBI|`GtqLdFXO#h+VTSb^Y)n~`S<gjI<|aE"
    "z}T2?q_@NfeB8r09~`&-d+#<j-mX7OVR|_e`JUavlBgBo`NME@6kA%u(f85h8SrBr@VI$iQ4@)5xl+=S=D8es)x?&>bK!<}mYik`&GOi?WxXv;"
    "Tia4$tSzs`Ir4P4BO8xdlCq{F^}nG{m~-@)j$DcFq4#Y`yUa)S!Hs9oL!EMw-@RaWpe3!CL#%#i>gf2#MviQ)hF8a5|C&mUne#yEF|;6_*nHWV"
    "SY69!$xeLebYggSt@-W}97`@LM71OVKEHA|d_CijbKaI1@I%8#s!!1TP4Nra7*nHt)B$r(pWK!;c$m}Z@x6V~$W?6#X>ZH6GPaC8Vo8nbw)DgU"
    "ok#yq|7A-|YG_0U^L+;5AK8(T=$rJVd?X0J`<@#3%02#Awv?<%%|x^1dph()LR-SGagVLk!6r+haqp(n@j%pbe)#zpc{&US&q8a)NP?&DM0}~Y"
    "Wz^dy?l}?O_J@m86}DsmemGBSfNB7FLs#u7ZAlL5YfN_f<sdck5v`rUmh~%aY52<GIovk_pOW2{QfR@y3q4YHjgK@Tuf4W7a)w@7YV!ZZk<bv2"
    "+}mc$;rTwYV2>r^=!pwxi2+^kHg7~q)U>6>DoY-&wB^hyTil$M?Be{rcWn9n*^%v`s(0s_&#KX%(JbkNMwnQiSlzQ^3tD5*3+i$h_a%ij$c<*T"
    "BpEe*bAlxu@mQ(as3t&1$3QQgMRO&muNI<1ztZP6<DANc8F+r-ES7XA?#PxPA9})HPA2onpR4{-d$%ohN8v|@`N)lLev&1gk8H0PMef|R<z@<7"
    "hSGxt+j-<0z_o0lBQGD2ry-7<{p^v%zbxsw+mZ6kd}K%qU%7AI2cKfeifz;t<I9bX+eQzbpssTdq<$(m(l;3~K->S=Xvu=j#QcOMzSBH1xH$X4"
    "<)8{+!4q3T%h{5QI$ZOD9;Ie}B=<<IQntjV1`3~Yq+L`WnL8wsyuRxr1G`3+B_2l>-f*P$DIdvO-d{E|pUmr`O76*ytQclX<MtkTv)o6fx3DE%"
    "Vh<c?OQv3q{OaYA&N*zUzuhB!>iEjGD1H(JK1&O(bzEx6Z;vgh-dHlYm?PCc@!Zq4lpgGnS4F{;K9+>MMC;~vB*rLPE|>L{w2a++{y(^&BOUuX"
    "(l{3Nf7F&p<agyI>TA0rF&mjbC~@E%k6gItk?sMu<n8V&A<Q?TmMx9eITG)PM~>yCzUKN$?AMkYA(p}9v+WUEdfzr2Ysu5?mQ3`qrT8FQ5~c)~"
    ">e_N>zay7p_(;zKs!h=oJrwPB*ZY2X@AtF-b6SRGE|}GpTe)nhgufVyp1otfQ$!yfOlr$`^0Ns)_!hj6L@v8s!{2}#U(lr%hHBqKOB&ZeGpD!Y"
    "6j)H<jw9_$M3Iu0d}K-yj}+eLE17&EiJih%!g@rP^p8FA^M);HSO@j=l?Y;X^OqyTBW!sT)gzbBcqA@()%LrO6y513&)-M-@B0$D8E^dGU<Ey7"
    ";YA9yvgP$qM=q?kWdpr4y^u%hGWJv8bkVis!+gLT+gI#Aj`R;T-&?R{9JRHNzOU8Cmh|_jtp$$sL9|?0%KVo*68(cCoqYXdMtnz(F0&*&k}YGv"
    "vepyG+gcy#3zq&w+{{Ct7u^n)6Z?@3@jTDb;%K_><h3qb<O5bTq5k?ka-<-9auNM|a5-^>)3)ME3pijJxV8*z*&fA_Ls@L8h)xMY`<2>-UIV*N"
    "c5vhb@&C9CJ>zT3++a%<!(;2ojl!`5xQ9)DO@h1q$zw)hI-NQkkBO_sypn$PNa}rDzr{x)-?AhroLUIHK6TKRY3Q%~BjB?h)X8^C9@$_JxEJ_|"
    "<HYxIIY+FWs<qHnCD5y-@dZ=i?7VRIOy<9`sz^gH^$~t=cuLjN3(zlk(i25h`+P<V;g?QK$9GgvO-s#B!vm#9dxe9+qrfrq{_zO#{T8}tS!u>k"
    "ZtC>+k)?6`<wI&8sk0!83=g#>mw=n$wm8vzq#ztuZWFz;jJT(AWEr&*h5292=}3y09(h>FN4}iF)8XTi!&eK@GUM=a_0bbC<J+<^mL=ce$j&X%"
    "6cg}Oa9ITLReE6seSDV~PwS&v^bDFYu_NRA6AR*c7+(7c4`knOOKR2w;FjHBMCY&IXY(i$9?M^vRgNY3*LcLYlp`5a`AU?pe$w1v(`X;LFu)Pt"
    "hmI6m?~%#i@TnQ_dm0~!InYm*PDGE@wZw-WN}U@l0_PJS0#lZe`<3XDwT?XbXh})<@)PUIDLvARSdHxKC&i9Aa#5J$Xpi*0?2$S}Y-vU;@}OIO"
    "pcC#~ab#UDTe>K9PJg+}=&ky2Ow>q{xu+w)(FqH#&^vj3BtJRXHiW!SvLz9`kfNI-dEt)9bLh(y9@#VrT*a%J?;&@B|HJ6_Q`B_zb7;R_-~_c("
    "Y5}!$mO8tI_e87DfLC*&X^VmFg@@ac;I^w4zG_!y@P9vAoW8ll9EZZSJ*fX;p_aJhDmF0)i0hGM9}`HC1^&_{*pXE^{3YaW6mZ*?+>w0c!bfm&"
    "s;^wm;wSTCc;wL=__mS1WW66na-#`i!kx{&*>WwGM_L&F{LGe%FSsYq$d=YeuI%zi&qk_^;97rT*N1VO3-*`G!~7)PNLSl(&lG3<r3~7t&qVkQ"
    "oIdf$Bj@0kS}Q!V7koPN&LfNCMUt0oJd$?>dgHhwODyvJm*>O3m*K9TXsBu6+bp>G0$NevgFl5mGS_@Ix(BU7+#XS*-RSv2;K$armOQ@zJ|BRO"
    "z~jI8wb%HwW9YgM#Afn0k6hW|$jmkLWO+v>p%>qN!pEX>Uwj4oYFV-|2|76lPx2Hmgud0TU?Dni!cA)TsV(_<_JWt_*My7-t+x+u8_@;q34y=S"
    "uw!ST-|nl90Q2vo;dP$Zd!C*NkA;csLw9yA0PZl)7x=_&VDT|D)?{LtADw%ec@_l62BWLbq6v!UKm$`>X{nVtr<pHfKg4nqt-Kg*R5_k4$q#y@"
    "Jb2%89R3)6^W~@|rH4~D=h0>G=NouG8F?s%zM7kkG2n&bpzA%<*!qS%7tH-cyjJ3u8^P(1Q=tv<fRWI=F~RPnc&3r}sQC%>0a$eFFSQZskz{Ro"
    "9=tLRPDpSOO|^x*!EMLjksb|fc@W{q@izW)o;((USK~CZr5f738gYC(2yZ|?_ZZ`m9eaIcGW?o?v0CWPJk)%&IB+s`aqA5|7KwXSbmVR)TiT%8"
    "o|U!a)gVVcJV)mj^p%WFJaU`djh*L_n2&s<MO!e6`JV$vXGO8Zudppy(eBN`{GKWC2wACXeB2Q5{`*+)A(Jh&)7TQ|Z^;4l;x0T!7QD<;@cY?5"
    "ky!9a1e(4%UM~*5BRU+>V3>LD4qXP`)lVu?1pl}T%p6ZGY(SqaK&RKMteWGO>TYVKop~RZyp-ge%-~>6_%ky6u^U~xF%va}-dNV05{IMTpxc96"
    "dgL=T8}=1%2e%F_?ELrM+XiZU6rL_QxDiHvmp8Q~Cw+Y`10DkmDpt&R2;v3bosaGOx4n)2+l4lqkwWAgJUT1ThL7N6>Uw20u4M_MXRQLZT;O?!"
    "(l|1$u}7Za6#~KU-c`_A^j9F9UVt3*MK@)hN*};wx$u~~>4yY$(8*Vg-=oj)Zn^LrZK+ustz3(F_%N>}XskrkVQOlm5j8w$swEaWe@GWg{Lw;z"
    "@L_$tb5h20oR}5BPo%75OLKhRH~dY?5J$G56H_e$&vQG{{1uw3BYbm+nkr(+XX;`ic(M4jB@Z^Ujb7_98tu#YF2H}asMDNys$}@&$>@vyVDT4X"
    "z6y+M!hPR?>Br#kiul8@ztnV?BNHE?V{U*k=<Z2z(54kV(yON}o?u%Jpr3X$^hoQ;cy*qaf@f6*i~I46%=ghg-KZhrz8}7bNnQO+W65ne^cB9f"
    "4LZ7AppQ&G$=H!viQvjp%yB5%Cj{O|434|GJ>tK_Bh@C`@`mSy1mc0GpiRb5>#6XdxAA=Vs4{iw8Txr;u*gfiSbH?mc)U|yYV8603_o6@P6sa%"
    "dAJS@M6J{ZyH=%hWDfO_CKclcOFxI;k-)RKO~H9^G@SfoD`87qV$%|RnqmX>0;aDWiRWAGNaO_`nH|sk{k2HD&mvXP4gqM27kJ6rXr^&Iqd#7v"
    "6SZ!Gc^!#+$0pR*JhYpyBS-Lz&8X?L)Xr1tW-#k)aLK~*_(o!QXQwSo(Gg7=SpU5*ks>J?bqL;Sx}W3)xBe2(C2058aQ3?7mPE;it^iwtf5MHu"
    "JyIc~BT2ybt!T9x<7|0|S2#4-M*`;9@*dwCfEEhK<j6Pb={hm)41U#f9Jz-#D+2EqSd33D?U9COeB|UuKdF34q%w1>M6RBoeHv3Eq2S5r18}mB"
    "Bl#})$T+so(>Db&+j8R)+^0OVho4m4=SUO0bH(T$$+*=cJqn^3;ffyQ@HAdI@UA0k(0WzdIWh}>9P5dXEPM=az+aQg(km528f3<Qz$ZH_`aTKx"
    "eE=?D-;u|vJyxjBhdUm<QEd;m6b0u?tXF+cZJfeO2BFt(ZxZ=B3+-D<<i}ao@K10oGzhug9Ay4p*ODN5@g=Vx;B&^IcawqZYx|*Fe^5Wv*fO5~"
    "+Q*U};A-`a;QvfZid>ifz9(7!r)uBz;0v{RV?KEBMI;xwDR9R6kK;nY@oT9WBYf}}O*{-eyPSHc4c8{YhqtXJvK<dFg&N(;v&U1rnM=Wy;MM^6"
    "sSzCgfH~y?Z~GjBv%rVW#mx72>2vx&-V|F#!AD1K!nyc73w%4!82`_?hv3l1;BrPd?g?>T?`KKhK;nXaPRldyt`^DI(xGuIsS_W+1Yay;4Bg@3"
    "UWF}*#63r&i&KENrNELX)YW?U`4QZ)Go^?NXSK))7Q+kI@HIQYxZs^4V_mQge2NAyU!qp$@Z8R6&`s%yE4UcK9CJ<MK44T;{8DgFu#<alW8Zx4"
    "bEAtbk#kuxFo`4kR*LKi0`t(&{lKXl<RcGQew%xYy6niH1n`pieGa^5RPvZAvMtx)swME+DehbKJ@Y14-N4ytoACyZZ22(DBPr1b2Pb>vDdY1n"
    "&JEr1Re3y87Tt8efRB8q)+_a(b_R2Pbmu?Z9!FfSf&DJr)dzew?@?@_hi5l+WNv+rbbF?1deh+Oc<Lboy*hItUbve`FSOE7YUp}R^hO<#p2T<o"
    "HPC>Xe8wD~k^kMX@g3mUPwF-nT5!_?G{;H!y}U=ZP^Yuuyw~3xDIC?7?gxCtcNhMiTED=(Gp%=|B{<jx|8o>9KU5k%d5pIM%Yw*X32^&*8DHtU"
    "+m=-H#Erosce7GQ=!I=nJaQe6cWgR!fv50LcSX#1k??<^lNciyxe1&OWP2iUD3ZdF`EPA`iAO$k9qe39uJA||sJC+Xq{LB~BQ^VbmnGj~P$$&+"
    "J+$833kKh)GxSB<ap3DTk%V`cXMXg5UpxqYwoC}xvml!9iRwNV{|HtNm`yz{Q=RxibtyPdKMXCAn%)Lm@1tkVpqtJo@Rgn4(0{dj<va1Ih$g94"
    "8U8Bckz0&85jr$3+*glUTwRr#$PK13|HGpkS&L>%8RF{w<>ZW-Zr4t=ZIEhKbU`(0DHsoXWVQJ&jQsaKq@!TPX}BdBeq>J>TVf3Nms+!Z<!m9<"
    "_26x^JHB!n@Ac`SEjPj7T=@0X4Lox5s3W=Xm8T<lBsjC5%-Q6T4TD7X!j&1yc_bQ`bPBDv`aAu^+z;nP2k^YZ<ZJd;TZYDR<l1i48s;-RFkt=("
    ")y(*&lE+jZe^H&4O!dHJ)&9ldwOOhI=ZjQ)O?{N~k&WaeGUJa#?cOH79&jiLJsu^4NPqO$lE02roaZZTAE9fylSlNFA6|3vez+TaNk|WE?CwaS"
    "#2(4Oyw9T7BGY5$d($t_&-<vo>_dn%vA#zSuAhv4IA+P9QnnP}ns<jS$p>!!IBHADMaD<st-+MheQlWlht5fBzUOSqB=qur>hCqY7wZGsW(QpN"
    ")s`H`Y}pgnM}p{yrSx7zUq?3JZL_qqWgVDxf@`lWHL<lMe}7v}oNy#dS4R#;^%GANf2j*+lrW!-GGFuA@y`_^AwN_PGS{!HQ=MY2<~y%w+Mx|p"
    "S8~pJYG4F9*s4#ArmLo<2I}Bl)_K5e^Y_BwV=uhTaeDU!{XUO-6s#rEo)~9_=Lb|4iN^i=4JEIf(;EHQ501LFg+2o7s*;1I%zX-;CM|vTtSh|&"
    "9#la`r}BfZBEbc_;hq`bMKh5o;LCEjD<?g*4n9~G1wUxMCv{GBwfVbV&X3FSG}qvyx2nN8!PIZ6=I<K)=$&@vw+M2JWWlSYIIFtjp6d04A_w8m"
    "!Fap??s1syCg!uYTq3^gTe483cNRR|chw8MRNrM6i4T9Q-78Y^sOm=Jofo;f?YZi)lEkBtt5KV&e#!*5z!B*S;kEGYiRksq5%3W8I1IkXn@{BW"
    "Qm~!*W`k?*ofP>n25j#ja*5-U$X7i)<U@4OcW|i?`mYh3wU)6hr>-*-lQ51)Vmrq|)lSU4JD4yY|JL&nIMEdThI5j{#<!BMF22mIg{niJB=_<D"
    "9?#3ksueD(Zf33nXVUMdRli(SeccML45vhXr&?q?F$z)54TqNWHy)Un#AR+7y*#?p{GJ^8!bVp-xujZ{`|Rf&hjYr{*ALzFe!np3Emxy#P@O;?"
    ">Wy{vVGY%5^zB{qTW-a`mg6EPTBA$Ar^UqU9$q>+^^=|2iBHZh(!1Ni*U{j`K=e^t;`f_#O0xa4g3*}hSZZpv2Y=4~*Z8((=5Ocnd%uI9eT}Nm"
    "71c1tbLf<6*XycJ;GqG;g7%cg$bja|dB|YZtJF-R=xB#%)ao478+TP(<@Wwo!*g&s-)rX4iDSQ2`-FS{R;B`6P?7p={#o^59DEY`-h9Sh9&Fx6"
    "e&aHx{x#`|RjR+x%U94*d5Bx{J*r3Xb&F%GF587iD+w=$xjHc)nz(}{Hw)mw&~m-#*P2F~SE8oy5B1=+w)Dfs@AOewM=pS2Ijf4?qK2BGV*=pu"
    "&uqs+)8)>OuE7`F$1APr03N~HanTX!9b3}j?VixbkC}7iQ(Ti3UjKsTFE3J;dM-0gWFNVI)JEiJOXFv$lgQq`uRBeR{@SbBf!@eigW6-?RAP~f"
    "aa|Zm?9s5{-^_RFRGWWd-VNlx??(TCo3etf>8bVir(9j!!~CWJajM~Jq%E#~=uZzG0nbU?M)X`XOLc2ZGz@iN{st`xTooG)+0uMgO6@c=e>aIP"
    "DO1CeTb1$259!%HA}!2!kKnLTE4|;3>_p#K__lGxax>TvnVy`sLu3NFbRFDy5igL9eM!LXk6@Ye(EEcf6TyqT=6zT6%V7F6=p~qgxBuD}JbUB)"
    "ttdZm=X-h8k?T|kgsEO+&bLQ12Wlr0el<e^Fo@cU8K`=uB790OjH71y(r*(#s;0aQSLN~kc3x+&Eg1b<H*17`B8TOdM(BkPuEqn$y8nTn!oxM?"
    "KCT-Q@!#)IRH3HA--K(LOsZ*ysg@uokC@+bJXIC2winuaJ|1sSQR+Nc_1SQdH)H8p`nNXm%7Y#$gT|l3d?FFg(bRS&7hi%O@14z-d*FGV_F!#m"
    "yeE0QLGAWjpjz2hb&IO{-cn5f<~1F!dK1628mvjc{4>xC&wi=C$_K8{p9{dlY4qIET4*Ei_uvDtKC){3DXQOD%9`KFpq84#@hirvp4$kf;#+?_"
    "B%bEG@8Et3da6mV`Aq^a1<pImJQlA&+m;|FYsuk6S7&T?WIbBOT1>4}w`J1;@(F%?q@ISLdqVwe$pC--E{s=SPY<9co(-}kYI={<V+`}Dza1w{"
    "ZP2fKEE(2FWH`LqAO(8zEV_E9CFhRYvU!yyJ<<Gc{n4Wp9jU-|&7OiUeQepyeajcJr3zU19L_CIKIiS?HThiG4$Nsotmu>a;KVJkGG<#<0cZOT"
    "1ed|aljgfgJynCiu`OWjj74xV^;CF1^CUk5iSfZB)Fgd28NAN(HC%Vzh|qlWVd+V#TgtmSuq*YLDO~M8;d-Nw`9qy>9XTyR=fUrj$zz{N<c`?>"
    "0uL{Nb)C+-I=sDV>1nRcZ0%~^G313hI=M(B9x<9r?F3Tq^;4PO7*(AEztn((zu`gFnD3acrFPLzZHA~8gF7acA-}U+EnL*qDmB526sqYCq04@Q"
    "Y2bGdwf`PG?L|&+G1mITX%c;I!)+I-kECF9$8+>NHRium^#oe44fUVi{3aHd{RRGb3fHy3_cWlVaxs<~;Q1Z+Y-k>EHJvRB(KhBcINI#BB}%yn"
    "U0=zP)cE}YJHxe9bH>!rk*W2q|9)@n7dc++u_ap;v>P65#dllm9Ly&rb(!8rJacWifR9RZ4Ud=HlEja|Ah4`1n&${N$c3gq%=N`CIr42in0w!r"
    "HN_mcv=Yy9#TJKge5CgF9CRfAVn+g~t83=(N#ML}<naTTdnSe@8(+D)XSnJMa3m=hyK0B(q{HwwI(TwrS6jmmZbdvF+Gr`9-Hh`ppaEu*A5ROg"
    "`vv!1EAn@V`Ry?@&rkH%HgFuj-esHjJ4>fpIMNi2yBa*|Q_Ysg^u-wJG8lbl@K?}v@tTX&YG+9}`s@~d>0?=21{K6l;nOzJPmP&(7S0U<m$Om}"
    "6Got$xo$OHCkhz53ePtFG`bIdOF$nkqA&dD(c<9#9CUBlhPG6PzaqF#GjiXWd8CCC+f+ek;BUL4KX0Pje{TUp;m_OP%ZXRy3|`vmqxuKm)E!Q)"
    "M?ajz3#{!+EilJV+f;kQSxwNpe;Ho{JvD%u>hi<Yw9F$aI=LP7d-4Lh25o=;RD^zs<>~{xOO`3*mipesJSq*qQ{z()*CN-6Eg4Y)-2-N({$opO"
    "aIQ`|uw;$M2+kcqod%#amcsR!;fim`@X5@-$r1Pmt+<FdtoRD|p!<EEaW2npzXYzp_wB*cO*Fs5iuP^`R~3W%Zlf&<llwSu%H)Bn=I?vnpjQ`f"
    "R*mz+`<uEuYg12Wz<gf+1s|g~rAA(Rf0K3<{n4G;D#ZM=fWtG=qs3~QzlHdt^@h6|`T1W>Fu~PcPhGt_>aSMub#=^P@UjDXZ?E}YB)Xn_BxXK7"
    "Xr`*@{~K#uE!K^m?MxqoU5~z*zhguDqcw~8dw=IE(`55KK3lrnLMP&jOQ6NuqOJ0y86I78^%EK*<xq6OXJWo2LQB4I^?M&z^Mi*gh*wMaA|cO@"
    "MJ@lPw=ZYG8^ha`(U+akyNl|neuY!#5%c8*(OxH2Z-EmdsO7+w;7&jC+F$kTJk`B;*+ImnTYT`u{O%!|-0g!;gCj=Y@<?ZTG~+N=e+JU8__qmJ"
    "MLLWJf96;+$-D;&zAk)aOFw$o{1|V-a7X-JIkF_0C1ddgiZ}i93M~c>Bp_Z@(O89-I&unLO4reroNz*>hn9SOj@I9AORq(a6sP|J@GDJ{Ix-84"
    "Ifx&=OkM-w{_V_n7W#DyKIIa%)SbD<KnwgzK;41E=ZmQJc%WJvA5{fBZwm)L#H-)WX31`H5L$pbh|6)X&j(>11_$>G!H<Daci^Gz{eS6C|KGZ9"
    "pQ}~lglYXLe>7-4v1dGEySthpj%t!l=<$@~J!*u`o$hM2R%nfM;X1C8t4A2iNp!;f>Z%36o4(6c#}l*1mm+iw>mX`x$xVDNG0p9|`U+k0;Xs7e"
    "$c#>)h6WA^*KZI1YKi{TT{>5<!4uu~S#qJeNYbfr@GjNH@Qd}x)dOJRrV8{7y%EZJ1JUo9iom_ZpddNFNWUND+Q_V3JVm3{s@u>+r%%}uPHsvk"
    "_5NL^`P<us_>i~teB|fiFfDKlE!EUlJj-mk10HuGc58k((&({B!_kghuizuE(z<#W-P5vcBng>B@h%4c!265jv`=kEO5uZ3GrpI2+%*#%S&Vs@"
    "p43;0-m&F)8cQAy^hlgAU%9c@k-l+VO&DrPsS&;s`Hqh~gR5H}uq0J`OKxlhqtHV~!G>2+T|Hg~FUEb3qf=_eAeQuZ`J*Cd$GDn~?H=ghkCP1^"
    "5vL}q>+qWAld?u@e4+N@tViqhKqHaw>e<0oc-(wPDsMSkg5iq6)YvX?vFLG2YS3p5(E62H+0qQ{wr`6gXWu$fGzH$k{B9_HkQ1CgfIh4R4lO?@"
    "a&;t_HVQos?j7jNd7UgN2VU-7XiGjc*T#jGv;%XuTz2GXT#pnEv!yZfU2cAt4gN|1zjnsw*C2jB!ILtK=OVnG6P<2{;(5sBow?@sR?vR;sZn@8"
    "OA<@kPEcKN$kp51TpbGTZ%1#K-w-!Ha+(}GuZPyKHizlv)_?T4x>^}*`hGb=<xPYR_5(kIBDChszq+Ih_}}uccE0vU8%0EDL2$%F??nrCwKg$G"
    "NnA5VHQy-@*E79cjfI{mN!?Dn5w6p&xEigEtG`BttM${>KKQmSdBSyjlfT-Pv6ZPxf1pQv=ToEP;M7Rf-OQQNlSPeGXX7K%!l#-4Qj18jo#uDk"
    "sFkYdx<u%o?%?~Y-o*2uYEQ5{516(DUA<zOEr+h+9pid`lRZB?nP&H2omJIWMm@JB7QT9SF)$lnx0?RlX};^c(w0=&A~a~GtNqIOO6YW3!r;I-"
    "C5>(a+u*e}@cew{Q-U}&Y-dXm#*<Dh>4z3dmD2onr1>36A1Q=}iS#u>t89XM>iEcm*&fM2jxOLaH{iR?-}5Jc`@i5JTHkdwbvE$ljL3fYXD%A="
    "SS0El-0hS|H5u!cXt+-^$v<4Yo;f{*FD}#jdqU0cW>8bqN=zoYkz+4Lqp!(tJaE4exOi{|<K}tK+S}5ph%F7!$h#hS<S9BWIanQnCeDWLd4`|6"
    "&H262gTL^<ac9`FA3t0VTzAnTJG0_7kE6-=&?DU)$z9Hp>EPGP@g7Og#F3VRZTW-#{9)cNo9$|w(w1y1h>l>Xgf{PkN4kl|u0WqQ80c!L0q_ye"
    "?={HPADLV&KHpWp5#V48)up>4wAJ(o-IyEyh9Aq<3%(jeF2M0S=~TORM?a!5KW7(NkIrB7M|I2)kukYN;^QUu9<n46TI(G>*&S>Is^rWabUlkN"
    "IB3Q-3eSI%xdy`-K0I^#acT?PJ4()PQx9Xw^)Ti)`ZPKN?Ol~;HN<B@J(B;itLNyyx_H{3Xz!0aqeXu6JxJ9-oOe7ioIw8_ug@6KO!rs1Iyob~"
    "j4ydp*SrtnY6#21Kdu%*^ToikTnDRHq31VI3!}j1tzbZ;AiN5`@hy6!X)of2pJ>9djP&xCZX!M4^DcO!X61M$IwhU)P3brf?eqW-n}G9Hz7sLu"
    "vkxR*J*ll>XvB4#A3wJ0XMD?kaQ_`Si~bzFjE?G#-_3BD9PpgQ_<|AONn~QPi5Qn<aT?=c;f&Pq>q7ivRJ3qc{K;TqcM)A#>56K4^yKc_=pQh;"
    "No4bPP2dE6-Td}>f)(a7Ia_jnu%t*1Fc2+QiZRV@Y01?9M=s!ne7b^_=<m=R;3hgh6XW-5if#z8q}W92J+CeCHsduOiu~w+H(6#$hpO~zPqy)l"
    "`S9wksez>{&EGYt#zV)Bf-~Nu5zDhZIF`sBF!bbO#%_K;xBznjJA&Z!dg%WdXwh5bxi{W<CfGh5{+>q7Of~;kLNaQB``YNE*=Wig<~JNVixgjN"
    "OAE&KpuHoplR47!f=F((%aT1F$qCOa3pHBAl4_;!xW#O_&pp?nYiH0;!xF$LEznC8>M$2B#Cu1|;K<g}j`YF5q=NH01fz|ZbDwy&v_jiIK<}pk"
    "Lkiv&`P0$+|Bn;}KLfs~K1LH&A*Yq_y_t!96LMSxOsR+VI7q%c@$r7}zy+}2NPRRjoS6?T_JbTX#Y^m_=Axoe)AzT<7rxu_iTYv=jkj6yF)IF_"
    "yzbm($ux9+W-zbsOSBUGFmfrH4nHugrX^8c;vL`EQV<<l`?@9HE?Dvo9!}mKjYZEa0F&3_1L}f5D>kBe=1{ZLkb^gii@&{T{(c9%m<MN>|L<cc"
    "_@VdF9+%KrtKe$(*J3*l9{e0*YsdAC(9>hg?`g!L?!dG$T$j}Rjx+f_Gysou!jZbi9a%$P`%b6U^7_ipIQY}YmK=qL?E&b@>$YqncZ+XXa`!KD"
    "KVi$gyN<*M*Ds=PJEH?a*Ey1^g-4>+wWKCG?ad`i&Vh+r>)BEPj{bxfe$-Ip#!b8(agC3zYPA+jME}*N3Cvtl>~=Mnb1PHB-9Nh;6@R)SD*l!J"
    "*h2kH4FLN`y1E2T4@5HzgrBo4#wVT-@uwfkdwe7bJ)JkRM>;(8mBMJRTHyAqLYBNr>Bz^Ejs%gHyX0&~MYPNyTSl<%FyAAcHrP^_vA<_t_mX;~"
    "4&G`#SlA8iQK}?9zqc*Buc}@N1Y0JEBmw(Jz+We*selpq1q;tY9?n)IXS3<;Pxvyhyv$#Y^+tE#Rnk?mBnO=J5lkG>R<${}5k$Vb(4U8{pl6a="
    "GItS}6ccU$H$Jtt{`;-D%lO8mE&hFfi|a$sv$1*ZrJ0r-!#f?GXv@s*mK?%wUZSU(lh-7%EIC1JlH-*sHgL5(UbZrvlZv%3gI(W;Uc=jb!5fb<"
    "e<Ot7d5$Ly1;ZX4!*`qCYXPrT;3Z#@qef_mZ&3_hP~T{^mF92b<5A;q?5n+a?~dNz9Is7Xji<ND<)nV{`pe?6j!e0OK7oVdqb+=X+A<VgUkr{<"
    "W*pg{*b>vV<y{&d$&Y^MA^4=0j?|mwBTjrrKD|P#wY6mNLywFr=8>k1>*XR#7Dl0-4iOLHauS{nLc>;vCn6YE3u-G<M|>vuy^&nym=>Y0;ivI0"
    "UA=?W=ve`uf)^O?ulfreIOVM+&$(BF>-cK!6@mu&P$#l9M31{@_8T-?KogHF`tFg5g)M2m*Oqe8sIeW6j78UfT;==U_wRF$WO?f=-}?E=I`Hcg"
    "^>O8<kE}25BeBwYWCYr9i203axS?}?=89K1+yG9x;pzwU%thk76^&fwJvAPJSHTw~e&gz%B(Bb-?l(lUWg-~VrM|08^1J#jC-X^9A8@}#n=L7`"
    "oEXEMe)lXH4*q_pcD8~$N6%XF60LCk1~@}+H6o|xdriN<o>=619XfnSkS$#q^PA+}_ig=S*s=y4xwnY<zObr4+Mx_SEH?c5-uyoGG_)wXHt4)+"
    "=t1xQbu-fZ?K>L!1H9Xd+O8krYTM_o=35Td!h!wh<$}~>4(3!BZL$jP*@{QK!t1fERG-{O*Mc)sK7!we>AjrZ_fDLnmh7iy>fI+EHEd}OcWq-{"
    "akpFYi*w_&rUzSso6F!^^S29Vp0#0ke{|v###$VlXbR?MfuA11-$7vEJ}`E-`Fpam%m+Noi)QFt#rrqQb-8BrbaVsw*`|QuS;p5`#6xe#HNSxh"
    "Z&ahs;*EqK9)M%jExDc1l3wI;2Ke@bv6TgPPJ&yn(D9+@ssl^$Q=dg1UITy85gy`G58s%M@y3I5&39l%qOr0E!#%a&H^$)s7ZVWYvg~UEj^{~&"
    "4uGS7<GHTl&F&6Y%?6*91z)aGzs)9s|I~e88gh`(%i9(4LP_b<q2OZ`c%;aAGyyvI<p=l?o@`HCcTxY38Q1N7w!EHZNz<Wdt0k8BP;cMh^F3gO"
    "1vi$&Z*4{=T{XI%y2z7T{`-5T9OgGDsDUNjRZF1TqJZVc_kuOCMJl7o8sdd&QdfDi;Ke!bB4a<ravtqzJ_l-89c{=tn?9KT;|SeR(vr&XZM%hz"
    "G{#rQB5sM{)LU0AS>cM@OXbMK^XU9_>;u2g!><*HVYh2&>139?KqnoC1IyvZQg;xU2;Z3Rv(=dje=k6<b%saLq7eb)>J0uLFAxbWS(SArc(4rd"
    "`e1$^mw9C&h99_hE41jR9Plu;5eFRXMZOo1+f7fszq=92T&KPQPp6yj7ONIu%)Z;nC)|4q&d5()_b~sr6FIF#z4ajPOVN~J@l`J+LSvKjYv_zF"
    "bwys&&wIgx3gotKae892`P)lskUp7BTtm<a!_dF0(D1kM7c;?xcPy2t$(XCrFFZdkvF^?@A4esAjPKG8`T#!c2&WfmhA$avOC0#AEj$r7j`_`I"
    "ODyU?q&WIvxcO`s4at~FQKP3{)05QWdvetUoqH1=bnwHpqSWN|{p#>R6vKV0ewRdYO+o9{H@{=fntS(Rev^scj%4&9_v>PQg9e;9Fh(`zFk;I+"
    "LI98y(}^d#DAxe67M<P&oq4*lE%o4!Va#PL9QuLhUxR}J%HZMX<(QSgCv<EY@)ZkB{s*1(VGwb{Z`C%x<FG{4e6D@FDZN6jd*F2*qa!+9fX{gL"
    "sljMr&dY}GKj=q%>9YZNmpbHncS+T?=Kb)_wp0tYr07#e)`8o-;j(%mj>Jjsk%g=O4_9Xa9mUeT{hmz-7BmnpF2UX1-3cB71iiSsYjA=DcZcBa"
    "7TkjdcekKHlT3fVO3yw2_k5f)>}GeSr@QK@r=FUf>9*8IaJY89n@ar%joSi!OTDyVJbLaQ#@WkK3E=3}2Z#~kqxx>Gi@{6F;Gfc9BMaP;4_$QY"
    "8^>(t+|)-a;ELw*`vN-mE0|3~?4*E)YM`-mz||RvkE_)Gk<?(z$GM^V@o^jY@(;S^A2(GT%-73JUB)=RRdT6f<h;b>=H6)9SNP;D9QGRwl|w5g"
    "Z3F)EF-Ew2?NnRuS!L_5)KqO|*g6q)cn|bJI5lS009#)qo)V)$Gmx7O%C!aZ)R0u<G-Bxk?PlDGh6stHqE5K0-)NJ&_0ai6<Ej$XT&n18TYvs!"
    "set}*)S$`kO6CZ?PK~o39dn?aOP#~MMez9<a+}PTHy{7xf=j+ww!XoBC5fH5<dSC-$rr?BYIIQG27Cmz%b=V5;Kc1{@R`&rUau_mthGypY_wFj"
    "!)|H`$9G8KuFA%^tNvSE>a5JExXq=S=66@MQp8aQsizWQ`!#DU)%720iL;ja(}tW`LhDelF@m@lL#$<k%MR1Wk?5~A<mR|}(ED)BtVK#CBTtP^"
    "E%!fK>NonU)*v))cWj`k5i-EHwCzJ}n5CCXoxwhnsrOENLbIU3g5cTiw6Pdo2`Q^}FnQF*E}Ph7&Y(bQnCg7Cl)k+AW$SilY+aS(KBTa9&KlsG"
    "+*ePoucIU6x2W9T;o$9N&gbORv@Yt^S#U`kc%&qG;Mr;qRb+ocwXTbYS}vb`bg9Cp<EllqJ=E|V;0vAE0v*>n)TIu8vD7r`0k6TfPR72|;J<vt"
    "?YiT(e&}JTyy!oV+FCCpE?)1l)HX2rff(&VJH<v|3-si&FN^_Q)A%R)I+IIvF5*%R$9Sp*KjW$*v%qrucxre2gzA))KqVXHQlEc-O&7T+&`tH<"
    ">{9z0yQ#WwY`uf?7N-9@(Kg|u*ocKebu3kTkxPxu=~6R2(CTQNL`Pie@k2|^rS_;5j{ZX{F2E0MX=@Ah;^s>(m8eWyHISHTy^nhGU>tQJTU<5s"
    "piAwBJA0D{bWxXDIS&n8-Ax@t-*19zu9L6);rJiuY|FA@=eo$>2P}M->r!BNBN#bIT%v_*4|S=l)Cd{K{oZJ<hQXG)+{aSE^zqB|7@c&ZtxI^j"
    "RAP>o1)F*m(E2R;JW|#lk~JD-o)R>|ZEA(;yR`0`MC;EBY~8CD_)bawrG5xtANiel@FVJ>@@NHe=yABW0yvtHm$uNuxxr0^UUEHD>p*bUJ7Ij)"
    "GT1}a9cHP{rIq@V1@4>gQWYnl(TAd20&QK7z9d99zbp-pj<<F4N!ST4=|_FG_<~vNQJ!`8yI|`G`2J5r&I@m@C7*O%qIIWsa3xwZt}i+0wx^nW"
    "D}jn`>!voLM;}oa>|f%h-c56<)9Cwmf58<oyN))}%AAqpl)CIUKDVVN)v{D|@^+C+=s}9s2W4Gq7k1QpEtQ%2>`#45&BEVneO&4aT5w%oYR@H}"
    "%6{Xne)Of5pCs$8xU0xya5G#q>Yc4uJ|s87y<5TM1nRCI+bq>?D>gr`)Zi!7?ZTnNYReLqDuI^vS;4V~&<@mw1)rfmUc1y1a5Xb4H9h<>9^RY0"
    "in`~dr7EEbPTX^;l#kFfaCRaz?{ZnIiM(8UAX<o6`HjxJP=^|(E7+osO^LO{aM{}PE|r!%lb=34q?SL3o(oF?wvt-vdS+YCDML;=tyHz%#4kEr"
    "*1q!UK@PqL2ky0X7dZHPQEKQKww_6@%|X2Nfv3M;iqZXwk(+7j(O<BQ{z&p5MvvgLc*W7K)O^dyi)}bZOb|8>K+D28zJ6LKfPb@~$+{%dI)1pV"
    "yP<8XfR`58!4)~H2Kl2wHS#98rhIC%ZqJZ`=$0Jh)hD)|4JS5+1B;`bbDf7D(HLzn(f)Y)Pn}<b8l=9g0ae*jcl`JqO%xGAjKGcA(bP@h*>Th|"
    "dGb)FFLSA(?DGpvvh#tZp5}6?Uxnb%6fV_dw53|12lmtMW$Na;)08SgoUWpV2uy&sr5@}h_pmg#)ae)WrJk94K3L{PI6`fKU3XGzSViEDb(VUv"
    "fSRwKrFPwRsWj*<FY0<9`k5E)V#}N_<okR_wC;%}+SHR;77iK)UmkM<i`4N8`nXj2*On?p%<SF^uCrL`-)l;(Bp-FhC!@%}G7nozYS|{(*aKd3"
    "QJ*|O+t=p%&GI`d8Z3aAotBMo!=JmcO%AYo3tf^JzTE>JrY@jga70pc<Z0^J413`VJ`2G=XVLw2XeUJOiD+o+2Y+ns2L953$-#`_u{-C-PwDYr"
    "HLy@Ch+I1#O#-%-FwTo;=9cf|9yaVk{=6c;;lnGhds-?THEhLQ=wvV!b6e{*Xx2~E^X<?oNjg#g-?H^ka%TnjazPVYx1~RaiV+9Y5}p%c^sf+G"
    "XX~$27h>HPK95(#)`zy)dKH?nAU^Crf!swc<KvA#&f9t*KAnJ;suB(7RJZl?R%mzh(v@45N>7YOp+Tl{j_03+i^%zC-q!F&f3QAS)|=>LsZMz<"
    "m5Ew4F*zw7daO-K@(X+|>jL}pcb_rj^F@{l>|m)2Jz{ioY`y@zoS=sPd^K8U-C}FGw;?PSeIB4xmL@U!cr{y32*!8B|4(YV_Owy^pu2j1)uleb"
    "$xqSZjhnlv`FC8Z1UmT3Ra;L(2i>7&>O(HbPW}C-rkjfC;ZjE$qj873tJ)J>YGG<OwY@0X0-t-s6VuS>r@;QF<<$Bw$)E5>-Y7V5K6<ICo9Y>6"
    "sUct^a)#8FN{yzDZcLmFnj57Tw5R?~=29=I-JaiLs~W9`g~jOhXyx<N-__vqTOEk$;5h2aMYLm}OZmFnI!#(z`_8pg{417PLcR_k<fc|lcT*S9"
    "GJ$eGEcs#?T(pqfS_A!=zpjTW_rgsz63!u~pQqNy`JEUj<)#+4c2kehXIIdCFX50s<is&w<sS1G>Lpv(!lqgIJ`lWzd<8q#E%k={^ne<*bUHV+"
    "XSYk;Dvs{{=~7!Mo|2q!Qy;f#o%4p)6Vax9$bn~uQdglnUZZpTl2W^oGiOs9^?=7l;)}s>@<z0Ll{fesp4!0o38<}GOa(XS$d2InAROI$kJeFr"
    "Xp?rTQmfYC??d2zjc^nBb=x1t=ME;Kv@Q)NEQpUDg;%?yebdOjszb<s#L|4Y@iP6G)s)=Lc`||FBZqB$jv8P%_48l!+XiZvaPTvpm_Ad4&xz|4"
    ")P7^pHZ`e<XP^hZ^#jAi_?Rl_G&J|}1n@e2n8JB|;hz)qsVzS2K%A$cCjY*gS_*qyp$7M%uByBrPKM|GQkdgP<F^xNjP>}i&KIo{p@rMa?`hPr"
    "f8eNW!>I`al)8cKK2RT@NMWhn<fC(Zw!Sd>7ajhY?FRPBMGY~Nw!Y!N($pu=oa%vQJ%(OtJcs;3tuPr~@&k_PHo?pV)j-?&U+R#!#Oxh%)(>)F"
    "9Q^)^x-$i1Y*~j|gZ*Ug+A!+LG1Pp8W}AD=22i&(_AzTX)<dTSBs0%X%I^;2lafpDQBU-9J8&WQD9@nwJ2QYbu<;ezb|bg;#je5BI|KaTNO=94"
    "tl0uLeMNu#{QwT=&rWLY=*sYNKe&Zl_?ge+p}nWoB6nc-<n*U1_T5BZPU6EW*v5zB-_lM}+RHPNdH|bdr@kvmZf#5*n+;q1hEJ<+Gixmzm35@T"
    "l)8UcsqWpBDgYlIM7Mv%o?RZAIUKh%R<U!|N*y5Ut(Jw~zhpPMAU?eLjqlyij$@`V)^D~hNUl0cjotwpJe+RpBG<76+HWs?kon_!qE!ZyZ*GC9"
    "*Vud$+M((VrP3cW_Xtj+UuC+$|MeIH{ab@Zl69B!|JHh-+(#c}Y73;Z${Y`z7l$)zD7AOCtw*6r7x+>alka|Ehs)qU6R&5`X^+Ukf8lO7@{7cD"
    "UTUpM)TpQ7?#I~8!d8pPCDp-cQgAaMoEn`xb(Z{j8QaVAYURjDbvK#yN@qm5RJ>+d?*|(zz{}F&S{J8J@!;!y<l?kLWxi}|J5p+Qt>>W^hLM~5"
    "_uyFgX?hVj5BzK$OfIIT8wIZGj>Yciy<+6D+|-{}$z8j0Qp14Tuwh!i90fnnw><C3xA@8ru6PO$c$LG~#9Upl`W9V~pW3ARV0<Hs=T?_{#lRr^"
    "vb3sF^U!BSI}$VGkG$Z!F?#xZB3sAdoN`ZjJ1{&E%^bCnv7w{ug1L3%u&1x^J2@i{b;;A##0++@7YJu-eSl+*!)GI9ZCJRlDly&cF?xaH>foy#"
    "d2Jmy!cDCp*{&~#Mh5eL(43+0>)H+EAo#r?7#xUw)Iw?kFtzHWQnP={I!@H);9w{*k*qy!c0~iB?{b2l=oV%!^)2Ya7V)Y767n4&mGuvbk*{h}"
    "AH^r$sx5>w3lZyZ-!W>kD&(Na)YGNua1m_RnZCXx|J<hDn2wDO1f$iqP($Iv3v$i=H8l_VGOgU7iFUgQPmTOWoM8W)#B%aUwjM-oOhX;gcr$ev"
    "HmXQ|*$dBaqc(0&yHncY_e1#V8L^7S|44l^5>DO*?n@ER`{3^j<d1G(eLv%RKhV}KiTz+=Yjk~T1vJ7QYV7rB%G|`wst(kY_$(pk*+YMiA5f|g"
    "+#G}ssD_Q61!x^g-dP%oeukgJs%z~H21b#ys#DKR;#{xOnYA;kfWrYYpRbQuFQ`78JDI;P;LEn?sra0uEBrbM%(kST@6j+%$mPSPDD`flQiF&g"
    "59+w#vc@*rDLJ^?3qOo1fEK8zlsh(E`PfpEKU!*gD@*mV;gef%_;IDmj<nR243_eumWu+nO*pPOWBm*Mc2Lh%pl|Jo$+7K~+K5)$jpmM=gC;AB"
    "Mh25p&cPj{sP*Ead&Vd=i(~pER%(Q-olV`@h?tCoW1dkj=k}H7K((Ix7kkA)%fL04L(pS#4@C&MNY+_K!zL#d*T9?8$)gAJnDy+(kXtUokt-@G"
    "bvptcN{)^|cVA=d?y~M1Jm1Ns^+){EUDjA4mJSo=4bj-6$WslTkT2lCtmU-+mpZz@S?t@2JOYPwCl3`RF5h$R(Zh-1CfJ$tt>auR8Ys1_oZJU&"
    ">v$tvY6#jf4II&l&sM=<7r@X&csC#oITBmQnnvU4@WI>EEz|*r(URTJMwzc!Dg!yH068Ow^F9Rg--z2O!tdZr)*`Of+oE1Y->tS(2yycs-j9*_"
    "DZ$lUYJlCHsr$h4VtkaRoE!dfQ*nu-gxKl=-}jzs=Inp2<#`=TjqF2iTIsINpvULHS)-`IUXWKdp$#{qhv!q%b_2IJ_%0Pby9tNL{e$1J+kv}U"
    "pM*bl+$0|0i}7fI5u9T&c8?F93$Xut@QMUiUEzw*6~xqSS=-7|gTY)pupI}yJ|}jL_>)h`L%Xo&L2AZ|jAJ+ao?{tyC0ATRhq--XjMLG6@O@Qq"
    "d{5SJ$M0dXX1A<^E!RUh7baGnWL;^-+#PJy#n(w)v9zUZ53?rs5{|zvpTW&z_^dViRb{^=wk&*(t<Xx%`0NbZ7d}72zOVWGovaZpxt;GDacmHu"
    "h4c49{)RqPr5LlGc6NCNiTAJ3Q%U$cq06k9uAG0F)c^f^>U{pzSyTDH_vhKJIh%a;&;K0rzwhOrtVdq(|NCsA^P2Sk+wXt>A%C<SC+AwpYnT7&"
    "<4NoVRFs&cylp;zBI`gq>l}-{g$Ix-nzXA4MJ?+(%Ri`Je|OrM=9~kXQpgJ><2mlM2Mm-;)+@$FGo1Y?f7L+eeI?#6;kz2L=DDoN%(+9IKFWIY"
    "a&KE9XWzNB8OZh$yHArfLHSOWl4`+cvqh80{VLA-*FKI7XPBR+RJ82JR!_$09G9Q%8(+ve!j$<6x>aG$TIch`Z!WW*eM7cz_8Tqn$+nO8$QhMT"
    "&Zo`V)EVSC8*SF~mi5`|vQ?6G-}$?eV~f3VEStP$F_+I&VyB%0d{)b`9jQUDXFDSEol8F)AIo~*(6jPl+o=rRpgcX?SvOqPpl;1pUe<7SGuICv"
    "^WNL}`=;YVu^*JDPYcKMDr5C@)|VDPUXgXodHu}mPV51-DrixcVt-_0?AYbsWWJO2c7{9axnGcV<Hf(cCZywH<ILLJTi#jj4`Qn#^Kx>W=r>t2"
    "XQ0c(f{bCeHrKOK$@%!6R11%x863QceMun-iKdV&ittp(w%GNpYjd2er7rihAQ3cFtx3&_GE!%XG4Bt{deIyt>v(M!+jC3?2W##ex6k!|vFpeC"
    ">Ku2?Hsg(sG5a;M{x6;%JAIhK--lcVW5G@vHTW(If7j-?O^*LVc%Q|2-;4KUIG`Z=$>R}c=*vOpJBcf3TX|Rp!^jV{%r@(u*Kus$leWKVvp&4U"
    "DYU7fXT3n^&B2JQ8D2rwZl@iw-4ekn?R;XR+}1_d*3u8*#5MG#FZ-RBSmhOot|rQw_2d~Z%REQ+Le@T)`_#ln601%>E;8n%vW`7%ongC5d$riM"
    "^1Zy~VynUSOz`K7QLrcXm+g@?#yNL5HECLojf)*FN<U&u8-km^&M^{evQ~OkUZoC_9Pr<Fd7MrDQT{4uS&@F!5oOk(pW=L1k@u8xDuUy}9Y6k("
    "Sa9AC)@HroTfBcM@99sdb8G@xdx_7)&%$f69!X_h1(WZc<7JKdRgP~2)1!ocoY;3#Pb}YmQ6?UDIe9?*)0Q15f3>IhgYV}kbMIOK?D0bU>~3P^"
    "zVMSa{u2MbcX(g0EdOLp#L7+^zP#V#_$x7fS|i-VaX+P9r_bWATrtMZyBXXMC*FfNUt7mMvY*&|KbxDwBd;8;lKk-B_}BkWei0r({%J2ZB$%e$"
    "*MgU$f=ON_rdv7uE$5Zb#8&_E>c?l@goBjfW5MfAJ}2eJ?)Tck0@6oO7OOSR>k4IJ(wi|#%opc4Sr<$=HlY(I8~N<I)U$s~UnMWj;vgi98f2!R"
    "j^#v3diBMzpKxu&|KvGJ!r1+U!zC`)SO$MnEEA&=he&HhiJ}`gIB3Fm$JuJ~zJuVH_a~kB6<_DJjDIEmDaVwYuOu7tQI!(A@Opy3yE*or<=87Z"
    "pCjcp<)mumGI1Mbn;arJqcs>_!{5UkzjSbNpuBJAj7@UbWG5%}`A>t;Zlu$<WzPO`{uR#qSq^R+NZ*~D`PPZY9@tajOk)0~(|<~YSWF+0`!OYk"
    "c`x_T9+qnwj;^TYGI2Imo4hRA?*VOfmZfTVKgi*oL%a%xD>>)=>R`*=iMJDu?znE7aou<FV0~w6BYt;$C43>8LvR+!XP8T+cWe;l_*`)CpSGFn"
    "jDI(q-1>5x6J>Pvf9}{Y)&>rjrg8GO_@th5>?F(Btej;uiroL(!NFb!8Ym&Srz4|zrHodE{<9C8Oq1@%K*is09A2*MU`_TZ@;@>7z{v@+t{Nqz"
    "+D|)G#g=S4*or9=<8qneH~T!4I2B#SMyVgGKhnC4eJNYDtRo{a6)YGM-r>8J%HUesPt6wJlC{XG8QqQklzzPDm?{nj{?|9j;bNl@UN<?KJ}sN<"
    "_mAVRwXzn6JoCVI%Zasm*oE>>&3D?m@8Dd1V@sxttt1z=6pj)9i1u}A2jOQ~^YIGrk^1Vc<PgEWn>n{U*CpqB#cN@S1$aX8@F;DxfShkSuLbyi"
    "z2E`^jkk;+<U8S4vCTmzCY7V#5;|iR&YWtS93pvckY%)!{2Pe~lO>sCTjJ!Il}?UdDEIktoY=g)!=X7n%yFW#<hgCxR?y!G(MAW=<nunF3pmGT"
    "{+1YPKpQ{)7`-Ysz5uX`bIct6PR~|`{qoT69m`-v^tZhJq0NkrCYei69FB=y!d2%JJ;CcKzMJak$Z>p@ElQrP)w;Sfw(G*>j{RnFjv<K*)<qjn"
    "{$}DfR{L<AK>d#V{wunczeRf-vy9)r#Tecn%5jGs{VV;J9CeD%LfC&9=S}RiC;BRacxuk;FTVHUyDpBF8^V~9VvBYhyN>S%uodGw!LZn=4{don"
    "ad(&f&IrDo7`fqLFg;cBAjd3^GTK-;M>MnO-ZE_CzZ>l-|Kz@o7)13H44FXgr=y|7B)N|ygl4jio~*B)lNySo)&>!J2l7qp92-Ld2`0(EDy>w?"
    "9AID8Bk@zJp}ToLz6^rzJ9d;c+S(8#;|WH8NaTgTS-0&2VE@TJ7btQPAez_9x}u!xrraX{5$&Qd%E35hG0urH7TTHsx!pvhMTGH+L3=<JHC-kr"
    "+{1t6Nw~Wq>t(b#yf~X&55{=C*mo@ZJ><J$vgQ#5Tu=5F{gDoPT;nsDTe=B0=s;V4w3#!zJp1<`NFNdq>2YXv+WYm?<gy4^Z-?)80I;&y;7ltx"
    "i+1{Ai)yrWhjAq1^*E#v#JEq24LRlkiBjgP+>{@#y^KzWyt6+u>u~#5mNna{FF8*l`j?OKCYSjQWqoXdH<0n>Z9#h^s+N3TJF}xN@ozek!W8`R"
    "mp&(gIIH1@V{BW%=sVgwK*HM&>7OKtcLAufhTNla@CE&HV+@^SEQ~8*g!wH))=GIJ>)3&TC-hnJPZInZltZ4m);b=?uLlhM|H!?O#4Dn92tF;x"
    "=iBh_8<L*4Jd;6tUm^W}I5u@kYC!y)iav%ht~vO%7Ky(n{qIOoxA2D6m+zp1NyxcmYE=50mg4b!w7D+X8bRav!~71N9X}ML{Vsgo4_m$kLpvB_"
    "No=*1wx{8fP4p>ZDe((&+Wh?v+s&8yj${&y{l1ZS@3Vgq`q7nh4<&H~BM3fW$CZ4aj6V5_=HNVYWnLhJMGKBke2-YfRx9!GR_t4u@%WI$k|6+6"
    "VT(}wS%JS>QAoM>#xJy!s;}|YX%gFOzFV*g4T4==2<i2&OkJ7~e0byAvT}_FJUjurTk+)?zE8uxt2xgn3W*x{DisdNoY3Th0qj$ju|KAmeIfS3"
    "PH$zcCeAmT{w!uJJNR7Y?C=8bf%vrypQRy2(&B#?zNtpP+-PGh_-jd#dxLEd{`ChV#prK064Sd6*ixRsYC`PN{%(qh4hVp??a@Q+&9&Y)wb&2L"
    "Hz&r*(?36o&W4EcTHrGhQ9KxXogyiw#*aPS&Dv?7=!+-EB$jp95C^p=WSY=#5Bw5O^c{Q<!Z8_ppqKIIV({5%5*)=i|868N^1Vy6Dd#A~`&T15"
    "Kcdhg5y&&gH|Y0UIABXIa3<Hwuw_CpRS7}b;HHjU8{Lw6mj1>=92Et_W%0#f{M=fuh10ix`cuCWkB<=K=bZ~*eHlv-;~YuR6M<bPN{k>7Z%OT3"
    "lrh2^d5Aq*2r7Y@H)82Qd2R$Ahoic{7fo}UwjP1ulEmRLN37k(&WjkwWJJUmFmVXptHZcEFph+XzSY=t2#I1SV_Ejv<c|Yzgdg#fjW}D6U1ugU"
    "Z9S%FyT!R>-Y7rDxDp>P1NUvQdn0&mFL<aPOnrsTCxEXIc=+{q)8_faW?n6sWGL@=YP$HQ&GURejpMgrn;!)n{RBt)lfV1%8cNLPrjTsR`1>=a"
    "N%ScMI}GI9CCM{mu)AQp5o50D6v{HMTq@2#10ESe%w{R$XjtN^GJQMG`0L1gIM}5{JjVz4cntm%QtFINw$ZQQ_`8Fw$&AR{2VTCzK|5$;a0qoj"
    "fC?=Q#;`^G(d0h-`>l=E&G<W){ALQj$uqNcC}>+Cf+N9bLt^1DSUd-&d=dQrQt-@?b=j928`a>PJ?Mw5PqeKgdW#}To+HXZoV<lsBByA5msc0@"
    "RE@sPf>XLu6qos6YmfG}PDvks-naErgkcx_;eV0ytv50Moqi2J3!l(-qPxTe*pg?1=fMg0v13Y#kP+eXJ1aE|cCU05?LiDpIw5m$C{+tC+E1P+"
    "g)kUVPOb&mdIh#Bk(U0@-Zi;bVG??SLZCO;tx0<?DWqo7k4_ZVGya+_ioVqbyTj#JVx`MIYDjo?IoQgNecHj}XTjkC`ZkGvjn6|($afWwq8qVC"
    "5xA!lVpo1!x&a<CgNF{}mgdB|)Ph$TW3_2oXCg*zxFIoEILbapE@)jEfmxS=C>O_GrTzBAjm$-T9*vNhIPvFwTkt-gHuBJ~rJQeHj2-J6xgX*O"
    "Tv;B@OaR`Z$yXNGi327wGWK?i(~~@tk~o~m_J_Z-Al7s6`h>nEA}+h*w@h&4sEV`)Mto)M+Gw*5-c@q=YQ~;<CRk?N4aiM#6B^Av4!b-D^OF+D"
    "y+_yv`z63{#mOPt$U!U6RQI0C^F3OhfPZ~&D>Z`rv#23sp&*psDQ|J!tBCJO_%tg;Xll4)KE-D+F`A6yGxL2Oc;BD%_Q76D;H@NJ>*K%FHemTP"
    "W0soWH5ga`mb)X~N1ry&7G}fFlPLz;qh0J><T1uKg816Q_-4FT>g;NC&t`N3<J(5;&7+O;@OzT6=6c+G>^_J%%ZRP&F|N&EyEA>M!am7^sL{Y<"
    "cd!$H%@={`K>AkW2-+wB-7yAzNdEl_f96j`{-Ai7EYBMbG1?*a`kKrQ--R3p$IEr<`y782PTK))29tX{8OIa~<}2j&54+7V&B4zx&g~V0hUD{d"
    "*T`$+{tW1abrq!suyq8<qI_+wPZo9JcLMd3JS)^4T(MvNPv-Lu2!892t$pFVF;b6$o9Fl>9^*=cPX;wa;}-xg#N1jq<2t#p;}vtPJo~c&dnF|A"
    "OTl*JtoeK)wmAVeeD8>cJ8t?c&qt1--LJ%P3oy5lShI-T$K;uldpS2_uK@OM(#QI85k=<1$w!WHE}$%hE9-&FB;fZMI%t_=i>l=F5cbPQzou@J"
    "Ya5o@>0A%KA^CJRu>n>p_XC??uoW0Ae~H{Dzo9?3_3BD!(Y4^U7Mw=DNWO!50NfOVQ+_et{B_VxxwYOt08LEa<^Il|#O9~^a9k6uFAdRp16nR#"
    "My<C<4G4}lu<d$_t+&H(@aJX5>Q0QjD$Cf@@EwJEG?*y`&R>J)vH0LaxUDaJw{<4@%`_i+fSltEca3Jd13yN<JAG((1~$4251xBrY%Q;k$U|;?"
    "myh@h0ynM5I|?kWTcq`iVZ_oz#tNq%<@0~A<5R|RlyR?Wto2{`e@X-DC3)uX0Ct*8TSMi3XRU`VFl*k*y?fVsgDcvv2=BZHm%S;v3%3OiPi#Gw"
    "969cdtq;Qmcd+BGUF2;(>xy4;Fy@}vKKmZp17n#NgK=;$ibAdQD_eJDOGBam@TaZ&!I@RS&{6nwE_l1=2Or{(#@MoZ4eCnxc0KssOnxdX>u1o9"
    "{P13hx3<313OoFY(Pj70_E%f~ByMFsp2nQ_8Etsnhp(|!*;9-MPVm8(OUcPK$o+kJ-xmKwQuqguA7-=fSuna6TdZZAH#VXf!1-+UOGjLX7J{qj"
    "!|Dt0Z)*AN!`6}H@hEgj4YXic3jGgqADS=NW1J1Z$Eg;^Uk%V|d9c9%#@P3<t?yxf3x9vW&-L+#+)otl{1$knE8{Ol-lZSo8OM{J_@6${s3U8w"
    "!E1YM{c<(9JZ|eE9A5*Rv?P9(?$-L9+$XXH+~Jd^#Nx+3_%@N&3(*0c;L$4VzaXEiWkB9}X6ss+ZM_aI>W|MusnO2E^Zyd()wYs<v0F1Rb^~sg"
    "`$+4&(K<eH6wG*w;-?eD$~t)J2X-rfHX02_UIa_E!Oj3a`{ZVRlh}@?8HOJ5r4N5R%x~Xk;roZw*$2p*YpTGX3AIkjm?oh={LnVr@JBi9vVhp_"
    "$mfImYkiPD`t4V->qNgKhep!36^ygI+`k8o{qU0~x?&vfGobBn)BhysyOn6QC}JW#{knl|uc1j!$-VPndQ7OPkGvS$2>7uzm@fqv%QH*!o|}8a"
    "+Ms7&G0y3{zXDEc5~Dw9t9TzY0^`jLMlx|e`+-?M0J)=s$j!%jUzR=$l#86yBR-5fFa5J=?*+biA#>a~*BmT3N5k*U<QZ}DMsIS?8vGZIzqX^z"
    "hw-`}P4ENl)0tX1L0hHPZGdyYYbwrB6+Pq0cZKP{JN_w6pVpHTMPC&ozASP=KCmupsOO{B7>xfmbDR%4J8e>84kCU8@9#!uF03lg4x-zB+xk#k"
    "^Bh-1XE3{&w$Mn!26Ha<dxZ`Buw}#B&b9rP#0~kUAwKL2*7p-DGUuON0gilV>z$$CmK<F#7kt6kcHp<c_#ihvC=Kqu<MXX>jm$;eg4l^hYZT^u"
    "at~b>;%D7Mvu0vm^vyZ8bj0^`;xr5U7lJ4I%KFsgrYPcO2E4Vh7ySf>p<t&vxi*aPy@b0?!`}tze^<u7qyv7E`HA51dHAvj99cR58<RUaVXqQk"
    "{3L#jM?0&Yn7JV<p$WF*-z{jLd*mE9G}Z*{UWUGm9FCR&uU>G)H*|LDFj<QUZUyfNWL`x$+$+NTo|BcB`b^)?d^Bq)4#QuA!Qd0dG82ENr(cK2"
    "hjZcd6tWID$NFQ3UTC;_9P9htX#A71_9j}b9=0h+Tm6WGZg4?L@aO4V7te()N6YW{jHwlxWtm)WMLYdu3==rVeU4jCoV*||@`1}uj8Crr1<+<%"
    "a!Uu9caGOp^l2`($VW}JjdQr@e|>nrKUlm;EPqB{{0ubnz^wwyd9h7x2D?MnwWPgNoGTl#H50xHB<`w`8!}OEB$2hW`7XJ0-EzP-@(p=wU?buj"
    "{t)eX9&99|tw^+AFL?eK<6c6Z?Ohqn!(~ITMKM_yofw<N7+T0Pba2-J?7c$9M;kvmCOPM;k1m_YxyoR}vWzDMada5FH$n>vKVHX9r5ST$K7TLI"
    "iqg;D@|z}p@J3UO1tVkOjFaTpH0*N|JDepx?tr;aV!0STu<@lovF}E|dZ2d(;EXSD{7S|lzo{HR!yRUPkKu)v=*7h{M+O*v56=4I|1IeM-EeXu"
    "^iNbv{CATYi(?AY_j~A`ht-uDNRA8w6IbAb+tlh`Iman%e~OwQA=<voQDeu3^r<|3S%l5sgR^?nXD1oAT&ryD=%zsO^FVag3pO{-*`L1UqDFYn"
    "=fYWI$hk%FVLa>_7f!jxvFqd>GWKaH*8tG$pXJ#S_}~m&Gy^-QVBe(JXG?LolziV!o{vEAK9o7u;n9z9-YZ!Ho2@Wo%-8^~;`37SoC9|6{>oA#"
    "B9)3}Oix0Tx<3g`Pd^eP(qC~7c@8R}WvL#;Ep>jfrB*DmR7;u1AH81$+~k@Kz6L1ef&R(R(^6&8{NXjxzv0+^A??5~1F1J&f#qcQKHWK`8dtQ`"
    "nFHqft^BU~4b6VbSE;NNK9$+G26?OBT%|n8MQ_m^F%z*7Iv~#kwC4b`4r*cW9@dXq9v+U6=RO%*a`rh7-~9&bZ{Ub#a&I_xyVaX95PQGixmnH7"
    "hWN|hxhZK4b_hJF)Zb@HjsMJk@(eleCt#13cNxPbrDkTfR0Wx@SmtINtkiUT-(@9!!T0&WNXQ+fhSauH+&@a~e{89WXE;`_+fhsG+JX<k(h}^`"
    "n)*fGQ0lT=Z=H^23pT$?9HsxM(B^yT(<$~ZjD1RDgCNd#179TMeD00G2V?&LuYYNceXz?!3X627l?pgU`a{R1n2AsD+d;V=gsp4hqZ~zvWo){X"
    "V@6W%Bqu%=%e*Yh&=1(A5xFoO-@OA@Ey)*w<gV-ZBbxKd{VQ^x_Rx9Mwy?$y#=Iwkr3z%S)INN5>>KsiMeKlXAJSB*2k^^s;&=-&*64*i+Xbib"
    "*-2R|Ue;EIBeMI*^Goc{I8HOJDEU1NE(qcMLiP!O=W=kYH~ndc&NxKwI!GM-X{2?@&RSm}@AV;1?M4I)g98GEqrm?d_@OxGE+qF8)Ax+jF9~E`"
    "Dq=?FEfakedp!$I+6O-lAf{dLPkuP1p48Crds+6o!292DVA)z`F2|>6B40Rp^aEReLi-ga=CaU-{OHM0_H8e}XUMgC;`QGf=DKcwc)uq6{)w?K"
    "8)m6ta7Wr5j1RxeKua#*obBQIdSLfH{8)hf_kp7!w4F$<M}Wzv^koyT5%_cwb)e|9yQASp&edSMxqtT({_2nJ_=M)TM{N-gy;L8~F4t2gbAGum"
    "+zrkhgdeA3-*LqLGh%-%=bBC3J_W6r5^N+VId)}B4;JI$gG<y<r{S0~WtGZ_ot`yOst0}BjJ<Eyq@JWU^Xdf8p>bk%**Yb4)<@!NBC%DiDgGl@"
    "d%#OW!F4cwh>QQG!?PKPgT=Z3?|!}jIB69A=}$a<!SCtb86Vl?w<K`$2C(~@zV`x;GM8E~8o1z3t!u#pIj}_`^7cdeI*##nFJjtEPVSCB6HUW@"
    "U+Gie1LyZDVnMFOUIQbYoSO_Qfc>O?N*(E{)Gut;aGFvp`0OhF%7#7C5GzON(=GUX6qs&@*2qgfSbfg)Q|A1g!anlcavSoXYq<G*L{>C}=qP-!"
    "pE@x+_Bs(}zI#a@R$>1+^y5D9c#B+<73@r8EEm#QDu82>WAlN07C^1HmYlQQpYdYLq2<Xz*U)IRu@&r0B8E<Wk!Rk(HJGnOUhdXRsVw+(1O6S4"
    "UP=##k3!d+hU+hI&LDWKW_xfAH`b&M*-7qRCv}_rjz^ohuzM}IwA47Ix(y|kiPfV8uod=g4d=e(xI%ok2_2G(W4qRJe$y*Wt$__DVv~l%`4@6y"
    "2l{goTQ4VWb5WD;kozFW1E1i9=1I)`9S>-GA9<uI*vKz)n$I@%z+G_Yj_s4Oe|+?hr`(qYUfK>(>IC-7iH7JI*WAnc8ElMnnS1a8;i~OyOA!F6"
    "BaF?b5^JxeZkxsTE6p=hTiG79A^)K-#t`r8;SV=_AoB-w@if=_eW(Zaz|-AV5m)QraqQ>fJn!MNgPgY{7<(dX#1rQ;s5j%FM;_z%55#zP&Lj7v"
    "4<f<MAqTdbguWtPj(Nk8_@yuVr9mTC!#1~h-ydHWpoZy${wPoGX*xxz=U_V@=L^N2{lT(7F}Q{{2h;bZ*zhiOKzI6^8VuB=4!Mc#n}El!_$V_v"
    ";41w(MIRT!r~70rclx)O{mWz1{q(;nzWGl7i-MO{_)o55zo)H+9Q%oVWo-a&H*<g6{!Hc`_51kdE$v^U-4WQUGI*8yx$dw}BgQaU=5e8obztrt"
    "xQc<_R^f*rI4%<0c<@;le3u$5p8`|8X|p_ANo@L?Hq+49OYAg9?zw~KJ+Z+XaO6W?zeSGh17;8GrH&Q;BsNk*z!Tv4opO&DdEZ~I$6~Agv{jKl"
    "H-<wyQm=o6Umoo;_Z5A{ADQ9BcjSQx_<dso{0N4^CYc}KLujivct{^^+LU{(V`G;Xxk*0kN8HWevqJPM({uA1Tr}s4j%(I|Xbx9*hSToQkBW>d"
    ";)R);@CAQY*emn2!4I?-7i>(WAEVKZwW*<IkZ+d3Gd<wm-f+Ng@<nrW!)bW9H+CqCe?}2R`8h5`?l(t^EMH3gM&C@}yrmhhi$3n%Wq!-QJ%XIX"
    "_mknCV<XAy@bY%}s|^^60WV3mlFQJHt5bnhcrYAIFcklMp{+cODJ?kb2%gU3^V!5>|KcWR%pv#pO(OHpqGQ2kIc%_&v2OuGk@(f0zQ(6k$p%+-"
    "!2h}Bx;gE>!e<ldSnIyv5F5MjLm_x1f>?P@?(m={4xn$vUz)fb2`@*sL;s+0<bH%jaOI@C=DVOZ*fRoMMXYy&57$?McfplE^{?D3l53+<)hQ^J"
    "fT11OqdH@$?fmZ3Le}jd2I|3s>662?_08vUZ)pqpEllp+*lW)7311IoTwmGp6PLx%#|^>jzv!6qXq5SI6wuP4aMBCxvK_4Zg5Or5=J<W!DN@$Z"
    "X6y;5Yx=h`pHJJV^}p;}5zf5B*ymobb#mw0qaQi)=P>w;B64XOOYJ}}`ocxKiQ&r>6FSU_ovZW$dAaB!>Xuc;|M6w6#t(2L9Qp$OIs;#?fG>TC"
    ")2?}WB^M;;^CIN9N$C2W$<T4sAccrSf6-w0?j!h~#lBJCVeP-@$|RO*5vF3-dTfcV_kpW3p-YG2|NY6#nx68E&vE#^Dp*;@IolpF_i>HK267E^"
    "_$@Q8f3f8QFfn8yHX%p*GWNW1@_o*~a1dI224lHusVvpWgVY-n$U&z$cLZbn-P29|U1q5V!^vOXmWoD)wxB+g-$@IhyBk!nRDHPz2JUH0o>&9V"
    "wS$wp1{e;Mx<B?A0yKTe)iTEtIEMGGp{qNCn?&g6Vx5RLbXv;q__(a4ig{W}>f;mW^b*+OMI!V2<{)gB0AG&)=WXP^V%pz<2Kh#Or-jqU!{<}B"
    "%X}>4bn3Yslc_^mYn_vrI8_K<J8tVFoIf=>Cg3gOX=JJ7J}%`G&!y_3`;W!7R1RvM)YKIp$o-9$P)DJ?=VI^mXp>?1bQjvcJDe2<e{LuD?<YnN"
    "qn8^q&hPkRF}~VO>|A(BU$a@Nb_aAfxaw8T+&?1M$7h3sQf-wwHxPY^#+<^Kj)S#-utzj;evmx4kk~57-}^ac0l7%7C40j8Ucb%U(sIM^3HsHS"
    "{d$4{S$E_E=SoD3^uu27!StQI=C`l|jAh3ZQ*WI~VX1?^z${qu#P@r<fl1n!&6qyQ^*%VGr`%@(@3bV=Y+~~Pnz9Bqm*;qI5<Bl?4m9}X9XLo&"
    "zL9Go72w;rv{RVAj6y44rq9A*z2lqT`dYz{eW<f;<}ueC+IpC0d}E&%k+}dkK0WQMMf0@=Lu=sp2x9j=ub1(&XpA#x+DYJS{X28-T@qq%B7EA3"
    "{9B(qCAmoS`zicVwF+8|IQ2wpTzVkS6k<ngcLzI7Z)nb2nlbKxKhicg_5K~kJ|5g`W?U`FcaPBd$!RMuW7$C8Yr;d@iSerNaU;gMkXmyZu`jtQ"
    "GPRk@ZUZ=3Oig`=ZI0aMk3ZtzuBURJo#2>uBG?MaJ#plmq4+5Teo07<Xh&{oFZZRuZ^PlQZrEZXTUY!ZKn@BapUT|CU$Jju>WVsWlkNdVwxLru"
    "fKzPvf_`MeH~G-rpE&;pc%?LUSR!lxVw<Go!={X<5;hGc*Cd7yKc$s5wCO9a<<Xv(Lg5*FUoEw{w<Q_ltI0Sjg3SlAPB0k%7mR<Rt|@?Bcj7l$"
    "OJ{Lh^UPj8Z05;%DZ$iq`r?ZZy~($p<dBWz!~~3SJ=i!xA4X$~$(%bcw%<n1m_}|)fSzy17%vewebJ}y;pEvz(a8IhlAKr)4BbL2<sy%DL67;t"
    "B@-tzZm^l2^K=2LKk(5ya(H9T(+N(f)e!yij@lJlHYBNilY1rD&XVtQpjlhf|0EyH>vD4DC%INjUcZXlTH=ez_(`r^Zv%U)iK#JYpq}8Z2fp&*"
    "Ge2UdDP#GIzgoci)*Nt4tu~+Y9oTK|5%hawxc3TN<w-xk$?r1o*CT9p3*1$qR;wlJSb>%AoGXQBEjVQg+;Jb@l_6iofUlYO{x9Q~`D8W6%Z<ea"
    "!A4j18A>jfHOV$P_k66O-Lv>I3arn@Fa4_G6F7G)?G~q<XkznU`aX`a_hLN1u&)c>^@ZO$kb4{8_q*6(G8p)Wv39_R2Wa1qoR$l_R7AU#+(%6!"
    "*OSTjd9ig`nacz$h09!c@R~PTaVs^K7yaACd1Y;t@iGtT3hF5GT>)y!*W|al*v%JCd`&Fm1rx{7SLMh<Iq<!#WA=w!`B3f|1oyJG%1Zj#X)L*("
    "TA>xWCG%3V=E-(!v<x19Ozv1rj_bu1hPY_Sx%v^q-4Gj}cwGuFv>-NWkgsH|t=`x`_&}a>I4jS2p;6PFah^%QcXFT72y{;dG>*Q2&0fRRkBBj_"
    "u;?0im(TYS_i)Zxv_U<_G!uW;f_wi#A8mk>Za>8i3oTWVKJUIwY!YKW<hBsF`{o>u!&lchZu>KMgR!`X#f#wnC9&3aExf#(xPZfa@nhkR*axi^"
    "#@|<{p?&!KD(%f=+^P4;+JnS7+@BlUMB?jo*svR#?-oAYj(?}%n?&TI1+<xf+}CfGQcZj;HR>N(OB0*MDD~<yu}`j<1~zQ4^bP;r1Dna=u4zrt"
    "pN-JgJ<%Qb^hXu>-Iw?!=G<SI>pZ>TnoGp;Rr20o&i8;k;Dg`hr!x4IYhf#ijfG%I?l-!{CfAwf(0&y(O9t%s8=SAl_kFu)-H&rUB7T~J!=S2K"
    "A7z{u>0gJTGKV>u7ft_^w%W+E3*dGGew`^iLL0N-&<|*Yj?b|*V|kBG-Hi5HPwseFQtO}cyZUcidy!mnbfvDsXHDR=`kd>W+{+1H?I*5I6aSxR"
    "FAv=4U7H*V@At`X=9ias$42Fnxv5NjbdU4AfSXofi++LVd+@suoLxeXz73(aAQ1%6P6=L%P-i7YM|3Vg9hZX|7JL>sz~8YCbdbB?+HicE)VY?^"
    "30p@KYxBTcnjq>cxNsi2>*Q{;zEI_Nd<UQBm;12do97d~vB^TI4Zz$l;%KU@KgIEV!AZZO<ZSr12{xZYuJi{#GubaUvDosbS))(ZI7-P_2f+<*"
    "@LgT%r^WPp<s@@2pAYzYB6TpwkDyNe*411$4?-tI%ClZzwKqEP3FC+Y3va+;7yOc?hNUjUyZ^|u?O?S+XL1~Nore~m3l5UWZ}jAmA@FlD_;NPq"
    "UQ5pQk_WW*P|tv|D%kN1*osG+CD2aZVCgBmS2C{AH-Yf;#dF}97(cnndDd0thJZg4lF#HG@C4*HKkAf3<i(zxXTxT#<8jU&aMxPSe;aO&hc0-*"
    "-@WleW9$>o*ycJnS-%5A(eOzF?6m@W77KDT4j3&!J09f9GnLI}e&o|+*yA&?=3dmyi?R)0<)E+C;go!g<2t<Cwy>-Visr!n8L<1vR_6Gka!)Q8"
    "NVZ1n>~QCTn}(|{^`q`Y^R7h0?4a(O2IfQVneSGSJMY7fJLPvDu=^Z-YYLY)mgfX#Yh8wOuS;*{oRB$cZ0tKw?k5J<pE)KwHaSg9+xXZMyY;3|"
    "W#u<s&UG5nJb`T{tu^-_$a4l~zL~iY0`TorbZcAw_LgfYVAc1mx!152F|mPt<Ua3n_^g?ixxfD%ZC?Rzd9aDx*V*F~xt!zEa1IxJ%0j)f7LDJl"
    "ht^TWwC;{b+<wZ|ImwsvmTLV>)_*};4IqYswwm8!Cu664#8qHwW5ZJE%yVDah`XQkXBIr)lYV|7Z%>2Ant<&rONf8!_%UGVDzUp0oPB7CP9#P*"
    "6f(~*v>%K{#dde`{gV#hxDNj3-2Q0O!Swy6{8l3C4S|`Bv=NT4MiZlzMxiwx#^|;=sTDXzu=yBVzh9<x7<R0MHd#&IHe%lwVB{2bEC^5UB7e1@"
    "e@pVoTouGKc$?36(crNNypor59^u$;#87(Ty`wxtks3}6()#g1Tkitr{@JOQYRhj7#2nxK@IrITyfEP3b2)musIgJG^-6h=m*h9rKg4Fd;Arhj"
    "ZaUvu)|CUt;7fk@8JicH!q#8m<TvzxWKMH$`EPPwAimrM7k|gM*#faK$J|Au79{V9=G!w?>wEC5FZ|S+bA-z}jGkzXt+uub*}4RHSc$z;ESCGC"
    "w7%+rM(kwkOEQloyx$(14@Ps#a}inNTS~(FOA@mlW}_W0wUIGA>4Vmwwhg6@YeN3c&zO?KGk@T~ow9BjJUy5?w1%wJco>b8)rx%%>Ii(7fI3O$"
    "BHoH0qi-qIej$02xC|jL50hs(h@XAbirESfr_YSt<oe((v}tL1o(YaE18(+kKAV_-N?u)m5583R9UERi=eX4~1yOC6rAC0INwl*&h50Na+*O!<"
    "_hk&-vDwZWoS#@pcm!Uj&OCuO3nb@y<Jb1+yRL9mFZz36ne!YO{nBvBOzQvs!CKeeYWSde3-mBHe@|>xJZA0-c=pD59v0me)RS>xn{kOP6%0?@"
    "n~xt;S!x1fcnpu9JpmtKkDtWxD0pKTgS~{GS2Ff-PtCosh47s_G3f&T$=pr7Aoo#5qG2z}eRRa&IQXh0`Y{SDN5OkT;i*F8&j9x8$gvkN!##4{"
    "9(d6kE_8>7GmsBA%JUTXryKjW=ks~89yRfG1)LRvdxJUdch=Yxp_{;G?%=T${hA}sLD1KW_`VDARvWuzjx^(rWS{i#oE!a<`#IBbu9q?g5w*f;"
    "@_sxtw>NFpg3o2nhN_Hl9{6s6#tkOk!?67);!&OpY(*Yi1Fzhs&DCgvZ=8D^`S1mt@sacQhf{=?UQt5?vClH_WijU0<fEDFmz~)4W}I_quNm9B"
    "4CeRji}XkCUoQ{FbJCx_{Ow17X26ZV<bGl_!yU%8fPLnn`{Lu*-Ne^lcq9(vXoj8SIn|o!&4Yz^WPTDj^$dBh*)8+TmE1QJmwq)Nca;H4+sO&_"
    "x|n(>3GHS9b761I{TTCUqg{HlK8#Gbuoexmlz#o-JSVYh47@V>9Os79zTh)&__Yvv^$*-$1Wv9A&rTzkrI2+^j-r+D&q?^LJ{rXz`<6q~q}yry"
    "6Z+oNX~TSsUiN~^+j9QdVCf<@TIyz=>CJALZ6$u}M1LPS*P?pElS}0pSD6D5TlI1B=8cEuxmdZ+sVzC;7#vkGrE|X~ZRSPa>_;E{mHA6N%^V+7"
    ">Ekg^nG={?5B}OQwq)3-zTCHfy(+@b4d_F1_Km<-@4)&W+FA}TZ6rqeFqXOWEgYPDBVUZdPuVY<`*6<CFL{1=F*Z7fZCX3m^R9FL)x<|7_|uCW"
    "QuZTn5*t&&<UQ)%S@2SNcs~`GPQH^Ep$|)CewZ?*FMe!e>6@&n(@*9R2fNec8JMr;+2)e;D;>6qhuwFFQb)*~3G!PFHg>0<q4+f}9DIah=c09M"
    "(uWglUW|L(X=)*OE(Nt#S8A(>gqBK4-I9s=<R$yeT!4PqXSC>VaPEsu^MLs@#A_5j-Oj5ob$w}h7Q(r2a3=9Qn!H~e{>qPUZh*OM^kE&}Zz47m"
    "WAi<5QCi}uh&)*J2D`(j^;_c;l6&s`)KV9f8oe7EQ2Pzsq*UCk<bC{Bg=2G)=Zcgv&yzRj{NvCgV~CM)_swrdBdFE$5j&r5o9B@4QZLly`=oH$"
    "trzGba5DsducyxZ+DNIUcj2MBmbw5>J_h4i(VRilg{R3uEj!WAQ(z5FeJQ-l*l)nsS6dn_5?anY8?#kvDEzXF9G;W@JjJgqs2@G(>r-rAf&9J}"
    "I~V2sB{*RgZB3N>t~WELV{&i2rM9NGRQd^Mt5@(qIJt`Vvxt`)_@x#2iou`1!MDzCFg}F#-od?*jCaHv^Be4IY+r|SRw9lA<$4Ns7y$?N1#2^i"
    "NiY768*P5OTTg#$v+tGWO4UIhWTwW;A<vA`#{*z(HJEVWzn|d0IDgLqpWX1~OwPHVemtk<OH6y6u;&!)?vIbt-xi$(o{5VG<PUjvraU!5p8e=W"
    "`j$!NScg|<1T!XldW~GvlUN*RnfrD9*=GdtK0>rIoDza<?+|Z6#9w>3;xzA9aNhl#?-@KjlQ>w8Z+G|`TfIS(Plu!Zz=FHX<whJVmuJn%cPZzh"
    "ffkx|(sy&Nd-!iM*d2=9!m!scFx9G@xz<(;d*vnvd&%z^V08<&T1$)_LBp0H=lOe^Yg)<V_iwqTL?4Ee6K8X*T+fs1fo1S>Ds;e6+Fb(&WTVZ="
    "jOi+Re<um<DYz`Y5gU>p4&bYF>@yp?=EolA_^dU@ttXfKka>;Jv)$nvPukB)Y$Yb<w|qDA$|U7n@8Q2JybgAm=O?!i_d~#YRX&q7$7k~WIc(@F"
    "&k~b2=E$73;GmJLr_A|0(J6JoXx=UO>ag=0JY!D-#yT<fE%2xpn&{DIbB|ygwBl;`?F;>sbrC{p!q>Fv4^E#mu4-XgOAS4N{+!0nVZ=jzv`8&9"
    "!$mYrXZWZ-eP6@pC*{6h`g)`$?GkSdFUz$*!yy)U>Q0`D#4dgaw<j_`zsw~|4k;rKy32E!7-1heejOMaLB2fbqxB-WCm!rIBv*M;yX@js>gbu+"
    "Z7=)Q2O9_J?_@Z;&UvHxH)8*0y~vf+x?9O5@9F<8bn<fQ+2Po~8a~=LjeYT50DRs8t{qN0rRZz%2j&^@AoAj0;$deN6Qf_q1JB`v5(o%c%c%vm"
    "UpaVlKY6wGIQqAa_`s(9IoD_6=PF}cM@%h$j^7@exms3Zhos=MEO9;&|1UtV&j&ZJ8W=y74*-8thygTS5Aw&#D(2i>u|?9+<a7Mk5$u%&+q0bf"
    "xQzIpivtof_Til8>teLXaIG_f?Z*df?a_?3Ny@+R%?`NoCwjAcd+NA)a4gu`!)M<(Un}s{iZ&a<9X|-P6AOtYY+t-2c8`l4eCaE7z;Sqd>3EJg"
    "V6H1}Y>P&R7v!19XLG>MBc<lkjtjgeXT1HxOb%^DUGkPBw|EFXZv}rv+WHDL<Hav**s%dMnB1$gL!J*IAw+`1OZdAk+9l`$yhnaWFY_qECvlR="
    "ocQKhn!3AeJ+`2&4-=o6k`fo#$OnG4ic<&i_i<vm&q}Sw&o?$MLmNA>Yk$UJ(f?k=cG1-_dI|ZY!6#dP?TdE7FP&15j|ba24rA+rPwr9gP5>)c"
    "7|-jmU>q(j11__B8b55y08S@i&+KN-fFC8y^WCx6i)5}Pc)dQhm&pbW<ImOL)tel=twD@_(FBal;~bUYni}LgY+skH8RxFuM(dS#Y<(L0xaUE8"
    "7S{SVahD@KZIFY<qAiA!f4aes+2vXreOg3q(T}=vM=oNc3jC1~eI;v!!`X#tzc96^7xB{sJU0Q${ovtl*tIutQ;IfyWK9!za3nS0^I%&qrdAF_"
    "pyeJ9FXD$vv$U4E*XI)>*T>LSAGB^7TOS;2o}2q&+xjf{e_7JZ4{(YYS(Y0u(_HJya{t$Tb1$r{Srq{9jFff6IBzXtV$gl#r;G6GEO;s@`ncP6"
    "{s#Bg$=82*y+Q3TY#?<IemI-PQoqn+m8mb6<NG}b9Dj7#&?&SD@Bc$iJTXbB<LsLYO>ztWB*4eX`@>}`z<n!n)p2w_HA{2OoqjO-4?iu%zOp7*"
    "hY7Y`2~jQ~K2DRD;*s<GlgJ$E)XCT)1E2lDkI%u}C$JFo)yxerI=NXNM6TWEB;MsW>DA<@0uN2x$-Q?qXs0mSI5g@PI7#kZz6MtEaojiT76s4$"
    "h>X3&qbE5yn<Q%$;zya^XA<9g(0*}vzbQGOFxVO-$I04q#8f)CuqCx)62_H>&tI}nXJ;$Lv2x#n_(wGRF?rS--z35BA&j*tdLa#X`pmYG{>nrf"
    "KWINI{J0A2o`=7${4^ZcRIWL3YzlmSN!D{gH(Vyh7NMU?^12j1m&R5lg`?s4Kx*;o)Y7~0n+G}h0r8v@jHJP)FVQg(;BY+sNrB($j-<B3m)}Mx"
    "^)Q~LJ}if4uvGv#W-mEs8e{B<{afMl?nBIP8sVIGE4BSg&g0*mjrVnAKGd${Vv55^Ftrj*T$ujUqK1v%*F0l3&&!$bf-zj6FTb*x*X!7$E1dS5"
    "TqXDRrsREde9(gZ0?F;k*orcaDcGVB{f{B<WJSl^mU%buQz*Q)0nL@YlDW5H7yGRNd(+Tr6XEjd`^~kcXksxV--TBto~T2IOs4h=RVwv#bTis="
    "E4=)Wb3Y_Og`(?w<GV)0L7SqMieK1LHPD^wCs=BAX-jni_Z88<-Ux*R*tR+OIA#m=?M-a?5ML0#C(yp}ek(QTEiw37sm)0&wI8jX2OH%Jf!l|{"
    "bL7#P^tmY7{(T}##l`N=WL^(^mWXj*13dF8(=HrR2Af3T*AATfH-&5qIJpB@u2KQ6XoyZD*UXh`n%Mr`Vx{gcaVGi^T;ofB>V~%Xc>sQ!Cu?=0"
    "^D@x?M8w5gc-tM@q{ZfAKifJroLBZT*lKU7A&2N|cT4$@I|8xij!XD9gSmdQa}1}T7;UxBQp@2Ak2Eed?E##@=MA!0s_IPaFcl8O-hb}UPwcp<"
    "wxzC%2E{&s&%t49OAUTOy!W-#??RTk3U}<|^L!V`*+t=N_G?Z3Q|_>(wo~tnB>w8-r!~|hli7EEFQtZ)_mhccW<2?+2eyKf)$r3DG*NU3bA8?u"
    "ZT1g(U>jp7h`+68@ELfU4W8#v<Gcso!AHOY*x8D<3tP=`H{dk#Zn)Tt^VA?7Zs(C_WQYfNwa_hj#!c&l@NWgq`L`SOG&Si2_;nDuBOe^w3R`Xl"
    "qZx_QXky@Sdyb`Mio2A$nz&AkcJ#p4o$0$<K~ryp5xYKU^el|sAMII}<79rtHN@*!>Vapgs5S8IA^PzV{05;J27<!^*x)Z*l9n+I0UsZo961zB"
    "ou&_Y;CHEWWZrhUH!&wzs!Dv8?@7GNy@%+Sma?`PI(K)NnXkPzSo}p>#i=oBlE+42|HZ>C)d+1;`y+lP{x{;|tDNI8Ha<yg_8*{i4|zVxP3z0V"
    "WrulS7<)IS{VqOczN#W{Nt2G~Dq{C9+G;R(T!w$W$Rkl`j|jO}fOyDAo4MeMkDPlD{WwjZ8qvqR=)yK|VP!Z!8|`nwS5?m7XE<~V_G`=gThZiP"
    "^i6%nkO@w$%<<v)VSO6%0`}`FbKP^i+>4hAoBUv_hxYb{!>SScm#{-7;v*Ydfr)61WlC*=*SeFZ4!{pLsgHsRnEO0ppVJ)*9`WS>;%{RoaDnzc"
    "$9OxRhmYt-Qn}AnX<dWbar04PC)iRIIL{sY)Sj^}nhkg3LwTn5BQfbk{_KT~pMNs#Z=$ZxPn>rI&(p9=V*K0%J5?YL^j=9V#`kv_+ev)q4$dO5"
    "$zGSG`k)bq(q>ZPtm14dc3!7}<m$#88xFQ!!M&S^l@;W{L)hduw!Q$)H_7jT^m`j|Q<u0I4rk>AZ+r1a5zbW!pJllVR%q}iSWQcwzRl+zVE-ZQ"
    "#Q}5K`g49T9Nigx33vPMpbgOk0cJk<t!1<>I!K;pw$!%@mU@f+c#VCp!;^`K<%&yf{fas$jX$xspFXnhJup`1zO2iH-mGSxi8y==9tOif^esI&"
    "s{}6p#@KowbwW?-k;d@W(J(lfTy^gt`&O4Zc`TKvq@~KE9R`DuqTnzauM4nYVYx;?ZqA86Jn;V+@c%d%-($;p)HZYAxR9yD;#lLGMY0c^(RZ6t"
    "72u;D@cMjoqYvDB9DDSZ-*A7Lb=SXF)cPa-ij&Y%?Z#WG3H{9j?!P8R1ESF8Hg&0cdtK@zeNG1!yN842%$7P#du`C$p5%?IfpA1qY{oW=zO{vC"
    "<UXKoVCWU&h$ET<OpTz9@1EFF59FCfw8XCM#2z_H)|zP;Zg{-RH{z#&OJ$zrik%-a3{H~kG||L`tbI`bnYpI@Rd@t^uY{`xQHRyVt~V!uzZv9A"
    "%TkMpw;b5@%>wdp5lgLTWGVTryefT?b*aYS?_1z9H@q2{^}mUD`HY%3D2g@@P`h0)8a4h-S!2LbS8BM_=%kjag-=%Di!a35Eb4(HqikK|K#U$W"
    "2rXaPx$eIR`^)@1H;6T~TYq=0Gf+3q2H%GzXXG=_HvcU}d>pm)_HX96O~hg%FzJUD@;FO>$69I__S#$9JcrjCjkzD&D{Ox-yP3nO2|0Ntbxj_y"
    "8A2a^)i-T5l;^Bz$9<u!D`S2W?gRHtMPKJRjGZxXHR^~q#9rR6;E?!FO)a#(qph1=u=N&l__;z_Pow=e1<>_XZQaD**4<{KAE}SO|FHG2>RSI{"
    "zYzATfQH(BQtPP=wf0MnEvSj_5et{7v+5qDmIjyS&<RnmY~2a&+0Y0rfep5>Z)4&%CHlz9tM#pDTknD!CveV8Lu~!eGCOu`CD5$#UYOVZ&Tl9w"
    "z(G>Rdm8@sr{2juN9MY;_1Z;fVz@`v%6;0D916F5qc+-3t@5;%);0OQJAJA~-PmL+F@#=yO&t4U+x|sty{V$DcU)s1>as!b!@tD*%Ida0l+V_0"
    "+M?gWY<;eWt)m~>`u%Y;x5PnWdJA#CVvE+p=x<iW-;(nzBqxmlPha5Y%<x*a`?h{O!qz=L+B#+^oS%<6fxH<XT|Jn#dv-UuJ&O9d>o8kaVe|QA"
    "?hQ``PFj<b?!n(_;Fkj&vw*%;rVb2X|8<N%ANKr7O@DtWwH@vKrM=l;Wl?7G;1g^gVe6aJ=+m*s4)*)F3O#km*i){Johcd<dyV58Ia4O=+y^gu"
    "|BlfYn@8(rdu^TUCAHE4TVJY!o#5FS*t83J=>yuhDtOu$2&W%1_jmYFGxpA9+8+8{>Q8jaZCgK}@W_Gv$4A<F51L+L^LaaL_Sn{G;qAvo(7;)3"
    "o#<7xzW2_Ktv}_ym}qijKkTpp{)#~d799w_8o)8|Rhba2AH+dVz$^PMYu&CU<Bf-p$@?>89pQg%T{eQT!NrMvwB7{wHleR2z)w<qeFy(H8-u1M"
    "*1X|fZ#1qC_MQQM*S&*ps27j$c|~%97q8dRNUcBMb8>Mp^lW-KxLzFdTyG8XzJ)$INzQ8nhh096t?^Yh>cy4tc5$%jO%7{H9^8QL$rf&YUugm-"
    "Cm`2eNnoi(a8YhI^ffsv1YOt`op}I#Uyt+GCHE&qM|g6+R@nUhT*irQ(hpZk6W`%2(7S2Py^{gNQs)4N<EZx<gTaq*lb5V#iEeF1|L(7V2dN=%"
    "fzw9;(yrDGi=p#MU^jA7H#l})LUbr~e@HTF5MuBXe4Jp6nSZjEXm`##hFT_vx23*jllxz^KDv{!GTs9C`r2zS-_Bf1Z-|X${b`x^cd7jTgl-6S"
    "p1JAHht;U5LZ~-}wl~~0jhr4A9H%2zx19xJL#SEF#}!+G2m0TDT5-PIBS+quk3BAsFRReU&hXkFcx5X*JPq!=$2lLt-RFv%bH#g1?LfWLyn&@2"
    ";m@z+Q%MJI`1?X(txuJ<^~N2x&WVQVoyFkz9sj=sqi6ArtV^pNnz^)^kl%yh_tNw|b6>5WKd^O!Z+7hS*K*wKN9fwGXh!OZ3|Xlo&REK`JUXeR"
    "Ss!Q%8Zrr5V<5cz13c^?&X>v@_A=+rEXG|NJ(StBC3E%NCC4;AO%Cr3x0CluT%mS=7aC*Zj_9~vugyG&Q;F|-<ikbizqNDW_ZnK~f}1Aey8^sF"
    ")l$~yp$>zqKGdUa4yrA`8B#MhLIdSYuXSi`t<RHlPLXf@<XI5<^B8W4E6?hX3uY0!FX61^<jl|by)ZnI4}1rpa|;}^^+Eg)x)!X%^X2i+uP<6J"
    "lWUQk%rnRFiNE#e-HPY5wl^@|1J1oR_-zJ%Uy*0wu#G>pML<^KzrWUp8P77gw+;QB8QvRAt&{*9?Pd&dGREj~Z=-cQcsgUSt;2(C{cgCe^TWj*"
    "isDbWDtkYzM`r@xKW$x}m?{lV`LpkpHMXuxF1bkFi@Id%yyU`$yKQ|VkJfW*m^qYc#D~*++q(8_Ti2IbZx6X}aEw0EJ4VlyXUpenJq`?ghhqxC"
    "gInX6xy|oUk2EJIB?2D@;j0wzTskyJ+R2QoF`Pua&4F*?q$9`HqWvo57j#Xny5th#au9u8%_eKe9rKa<c%t+`c=G8?G(<7RnK?!;7)Fj*6cgLe"
    "OmJaF_;&eITc@Bd+*N_tu4L<8OJnpxY?Jf~JW5XJy3W>Ke72^U)=NBXeHTCYj3@t)<0AIO=ty*v8~NH7yVhGArTsqHIwd}@i!XcNp975N1o7rh"
    "?CzOJe6}a&e6e+3#;)>{+wrY0<IP$L&VFX=*Xxv;#F$dPj?uZRa^4h-{|x8CC;hI#_l<2`15M#UoV6$Jhmfy&QQvmsJDC{u6j~&Vb|T3$H;IcQ"
    "<e7gM-wnq8aW(lL+jT@Y{Dx;+!x`R_z-mr7i1V*GWozG}=J~bSV0-5ybiK^U1O`*iu=U?pF}gW%Qk2~I8H}a|a}7qLfff+c*mD<S?n!=`fu9?p"
    "carn{2wvUK<7@gEpM9f~$+~V@Pr;Av(L0kVng`<J$s9j|bK3XtA-?}k9xL6GKKl_9aM}pCdTuJ}E{SJZvk30WJ{Eis%kAOO3B*lVcy0!oei8hW"
    "nHcm$Z=EL(wxzFO#K2YZonUWO4{`+GE$6r_GqisH23!-Xla|p(a@`1J+K7GbNbVCyQ#GX^4qAha&_g@r_bTk$fp{NDETq7HKgly)UzvN_R!~QI"
    "c0m_m--5ffzWdDFXOW559E?8?uk+Cu39yUIeN~)#slXOXU7~-Z{NT{1XcO{c@!Ry7`pySmUqEYbCeJ(uhoxvc6P%O@-IN495)j`~6X3U5*t$1*"
    "KQH5$HCXHGwymSCp(pt6K6q=(xu;;mr`WP5dFEocxo57Ite*?6<sSVN>^Fs4=Mp^Eg0XI;o~lG&>Z8Z%Rx;~iMyzIR#6a|GvvzCjGqBWm{lSSR"
    "oLv2wx!xGu!KE&tvris?L*S{U;3|T1JauaE*|*Ic)EB|UpY>?idBg%az7Tr3NGnU7B#*w7dF46peCnxHobxCe_>7ya$1uKmVD}DuKMnhwW=wm?"
    "i;KX~d31FhFcyr@4{@&4jI(4LYDamVLGFF?H}m_n1Glr$gcTRb!;I)gH1=F<RS|zbl4s1x+t1i9X#zL(vc5~*KI~F)@Xs(`OO2rxdW<d3qEl8B"
    "w^V2+OPx;cQV&Uzg~?Ob8!OeJk5cQ)xs>-5OYJ*isb}(x$9bi4T~n&vR$Heb_a~!%PD0EdWy}x3*uk#kX)qB<eU@n-I%Ot4lKE`N%MJ01&o4L?"
    "ytJUkPfsonkaf4<_L<<>0~_XWuHh~sw`E8B-$#ShJBU8ID{J3S|G_`oHo2+Y|GKLHYS*}>EHxdT4((;@cE@E64VNktZK>~R+|)XG{+N827~8gz"
    "c|12+YHkvjswy{0lK+}8zA|XHCvbZkbknZF=G?vZnK{pf^`wt+EVU<{rQWu;RDZZR2uypRv(l3j^Dxf5^uGprt~JN{;)YPL`2C!%OM|No#LriJ"
    "RfKxV8@=$2_Wn|1$0=Z`qZ2HZ7aiUw#$8>O^`C0FRQrsUvU}RPcM?lQfW17AU8;D9n-Uw%#cwkTTPpGxdOWpD?Re@^r&778hhTNV9DI|@QaNgq"
    "8*Wh3e7Dq^PA(Ps7oLF+>JEkDGg&HAA4_dnXQ^BCaSyes7yYj<&#df5@1SY@!TFBn=qL!}DK<?UYU`QAbnA^ub;Zy9h|P+U=kUn_e`@=Sma2Zk"
    "Qfc7rGi5C`=Q28EHTs1dK7trtL%ur>HtON?Wa#5p@J)F%om_7nLEwyBiW|VwRq)V;_-o!xsZQ7=6b>R4>WW~n8@{_tZ2N)zB51}0-NDr+Vv@K{"
    "AoJtlw@=_|EIIR-Tr)z0CImyB6B%D-9HsS-*60lMY81SmM=*BL%nMi>{n;3wc+5rTgVXQ$`Py<~pE@FSb^0#Xma*?cd^VN#qS274<o<8^`2=kl"
    "{~k3|FH6lVg|2tzN!^~CTnEp6CSRUOpww34u`N6_mwoOK6JNH088=I1B<EK}kG051U%^gC>Wbpjz+tkk6YxBT-!{T0ztQDyi1{br=ni%BgWT93"
    "-7pZlT&)iWVdFXU|7dB$V;RtUJL#*eg>n{KG^cL3iIzGE*W5y{%GxI>f0%1~!{OZ+e`l_4a(?1X)WFzSYP<pP(9hA>0^RokUzHz1EisCEB|@n`"
    "9cY6*>4P3_K%3d{X=?m^;JWF98$8eoo9E#50rkuWYQr(^TE8Hdy{Fwra!(k2Ovl(K;)4k4+hu5r66mGb)a9Mw%0=j<l-Mv2TW+}Q20lBEUid=Z"
    "ZCaUpi4DA{uY<j)cd60C;g_7R%-nuoz(q%LRCRLSLNJ$0=EbbQImw$_<H@rbW_`XZY?IjkAThm%+!M_hBFK^5s6(28*V}x5h}=7{xcQwk9$aw("
    "3@s;jm%?}3sI3OzGe7wq8Vp8J160PoEvXmMk}uj}A9>bnBL4kO-tSLb6yn%LXtTE1VHq6niG5!%?ndB4?l(Wlt2gyhYx3KA>gVtWjE~&w_SM+-"
    "7H!Er`=RLE#pK{Eq2yrlL>Y2K3F5jc+_jy*Bhfv}$m@j}$CUI+ooD~mYp^-Il${v*4TiJ9hcd_e8#uD@6Vv`4w0xpx;JB`(<QeEU<iz;kaNbv2"
    "`%srw;Ip-x(a_|!^=O8%<g5zRh9#+yTfiZY$;Zjj7yBd85%{?$__{I}%uxTHVhnQaMRe71xa13Uep&jujM#gCPMDgCn5VWaLGAFAZLXK4wowB_"
    "k{^rhvD85{(m;F?D)$P|R&TIag;+`zXsOl2E8(lkQ}^V3436pFRdnlK;%7c_&<kx|61x^3Lrp?Lnn+GrOa9CSetUoyFPXo;3p@n(mBR*?(P-td"
    "X)%ubj`plBeFqzd$mOAE&tK@(z39@o)Z;%(DCO>BsVmf7WiGj5=Pq_<+d}Mxz#+r`Us2})T}AbT@!5SfiJ^pu^j<}fA_{^?=v6{f5b2=^1VWbp"
    "p@bTW6zM%kN4m6x-dm6+B_h(LNf1aN$=mz?UH1KtoRbss-rL=K=gxfJH~a3+EHtE8vLTN>rYze<jDj(V`dQ}@mMRWLj|?(ozzOh{T(0Q>rOsl@"
    "xy0!6yoRiYo9EoMpKbWMo?T0I0Ou$I);1zXY*fj<zwrJEy)PWh0l%-aCSO0dYgsfWFQ~jlBnf`#RNs)V4;WH|xa<V?F7Vf<4g#-&u<5-L_8yZ5"
    "_)HRimj{DAtkDa&Jsn(%LDO~xOS*aO9s<K$_A?@Sy;tkKkDRYk0DP`*9PqQ3b6+EG-oUzS(0$%G{tj`IOFwVN`$-%#hIOz0hus&#muBxP8_2cx"
    ">0ZHLUjA@m4y}}%&(FYjg0aE;>*!=&D~*nH;?EVxSq~w!?xtI+%|81+;{R*5=<mw)cfj}mweJU-#KdD_qy=+(#rg*5p6u9n;5zVt_)i9}M}dFA"
    "=<i<SEN#HKm*7DiG}TD3XecqTlAM0Ou6>B+I)#qyruVZDqjBJAZ{{|fn5_Wcj0UrckQ;0zr*z|!gRw>1BWOiF6H5&1=lwRez#lnRGh%ltxztc%"
    "u`Khi#kFqrvFia$0~dB~0ylNv$#IMojND!i-LC7Yqh&8=*z=9od%!w~l)Y%*H#!O?9n#N?Mj8^1*3QjOSd{(zXC>XMzJTtB<WsrG$$us<*83lF"
    "gB8QENo8Usoq3PKo(JzKwU%|s2FKk*f7kq#7-5XM&Ubs_xEc1EjZZac2j-De@4<&1<h%`a&3Iz3f__$MFg~rnCx73RZA}e%vD1(cG}hc`ave0n"
    "S7$9%k$H{LJs+{jXZV$4q1{B}<udf<e0-T0Sp^=n#K$7hsfl`w^$e-BgSjV@PqH@d_V^&YSPlLe_q}bG>)0|LKKKBh*aF{A({-WX^`>Z|3*-e$"
    "t{O67k|{dI92}dSwQ2R6PrdbjxBV4(eFWT3BiGsuCw@s>=FDZtUlR=p1=ByquZyy_ui%MD&RYdPxDaN@P-5vzbZ4Nh@BhGhSF3Oo`N?zeBo!<<"
    "n+u*nXEjSDe=-c2hbCMOk7uCm;x~$no?*zCTOxhd`_xn7z0Yn#mYgx9=nAk7?kG8hSo;L+$NJt%FvJZ`$DmJE@&0jglMJ-|#m0tw*V~Z$VDKKU"
    "b7PvW4@?dYPL#XM`>e}NV!0T(>N;|r%iv9!0bs=*uGNcpy#f!i{#DUdHOa?X>pn=}{}z64#V*hFvp@LzH1zaSy;p~GBx0wM;7b>M?+o76-;=D>"
    "bx6>#Bii`&J@MEEJunLnOOLnr))@F<FZ}$#VticJ1cC!&S^I=Ie{UVIXiOdJ-7`Ht;%g(kv02wf-a<TM`vLG!$JzMhC6Q6Y<|g805HWVXfxPRH"
    "tZS2G_ZQgw5T03q-`1``Jnpu8W4A_gv}Np<zOgxXJY$af0{&zSt<W05<k&aSNT<=9X(c%BxTQkCka+w$QDc5%v<%l8g2tQE7GA+NQ*PV(P3y@V"
    "aN<sUA}4s=pZ6jw5igU;D~XrF<OdTrTj~rs;=wB94&d4&{AKJKKBIH7%ET?}u>-w#lek(zK6nM)bQ0~A6|Ty~817+*P-3X}OuMdd5*l|o9G4rM"
    "JQfUJ3OLyxoGS`G4QJip{5ayXICiRw?{9>QZ-Zsk8QZw(a6Vcy<CUeh662TA3nvlfmszLmT@6_WR#${0-h*cw*VVlz4N2tpUe@R>`bR(S)pwJ>"
    "ryjPiroS`5Pio!J=OrHm>&`Vs*G;zd$Qm$E_f*(V>~#hMF2U_VoUdysOZ7?dsq(oE(OiCk*pC9oDuQjT_{<Kj(*WLGkDiLgFZ46P9?la5$4)+N"
    "f42~eUY$}BogAiXQ(Efr5Z17QNb3~V^8vVrkGy~@^N~BPVC*egXR6uc|HaZQHLx_k0w(qWTiPU%PqUsA$UU;~vkbmH4(6@^hr6IxR{Cr6$A5zU"
    "L)Tt`KLT4@D&JP0`dIJFj<!@fIQp;tu5+^eOxAe#phPFu0N#0vjt{^;+mjPj<yuLJ_&&VZvMhQYjOm4Dh$x4S#h%kI*>#}zz-_sh=Qn7Y3-Eq#"
    "d~6{x@s_#X14nCvXT!-K=jeJI5#Tz0G4C-L%9=ja_oaxx9>n6uyj~NZpUpTofi1hx@(<wA5%|JN$hjbMJC3cNaO`T1&4Qn%qd8Krmlqr6<2*aS"
    "=Do!3NwBhOZJXORp#M^~icIwH6RFP}bWHw%@6>}&(pXDfhvYhVpNb8x;aA)7g<qKOFx@XoKby*HG0b@@aiIH_d=FpD<M?m*eT&$1<uRn<0o&IS"
    "d3_aYJqF)7-%n&6KShbxo@krAoM#~Zw@E+hfR0IeqSPnVz-aWS1$N!tjIJWrO)gHp#~6;!!Y>e&am3L$-N%cZYw3sfv(JC_M+3nHv7zW9eC`w+"
    "oCjUl3=Un6J{rdwPp*z$i_<l9;07=ubPfJf!I1fI`ol@ayYHyqFt!9;_Yj}Y(u1}74G!jK75@1IENKq@6oLnTM++S5hHrn4-}BRZDY|Kq?g@!r"
    "hhV;4WJm>UToK-Lqsw+;%YX5a7sPZua)d*y={2-ZdtJi|ol|DMU88<AKGd3ZKVL>9njEM)|G&8c3|x*@;<(x1-V)YxEErh>UucSblXRWa_wDD5"
    "qrk|uT=y&*y%?_>=!p7r?b_!z7{ea?#e>f;=l_rN^BCxdtgKZMx^E3@ulJ?*9Ep#!u3=s6{jj=!cr4f)PK=f4f-i9VF#mV<A8{=wTpNymHQ;<x"
    "vEM0;k7)60cSO2l!)a5oKY8p)u;e5BR@ayMoV-!@e_DrL^TA8^!M)SO_A25w2kZ6eBY1;cZFM`lH(6iK6BLhrO!eO%oQu{#>+9#I3KL%=@vp+@"
    "`)w0+|8#tY&wT{{#$$tHtmOuM{{lZ*2lmeb3zCSx2gK(_T?_dbHqkZk;N&Pc%SB$+3Y+x6FDeu3y5IL~_~a}YVZxVl@WJ?hL>?1c#jxkMjI#)S"
    "e_=QJkQn%6zdgoraK&q4G;-9tviWK$w!TYT-NkwLv6jE!=eiD5WjLq=wtfs>6aeEZaGhVkEWPjHA26aIYq9}*T_Nt5!rgQ9a};`y7J4t4@mD)y"
    "sSg{VWf<=`^l=8)ZN)k*#J|FI{bBsBvaSKZASRQuCr`Ch5q+P<G~^)M5s7~}@!@oAb{GHrnCon51~-z+pU#Q@?g5v*Xi|L4i~ZW7`!6vLT`RX8"
    "aqtM+cX;em-yZg<PQ+tuZu}H(S;X4>#b+I?$z^;h<#ncdrhV`Zi-G@qjK<bAF>?}c8;PCuqsSA{Zz<R*oVnHEvsx!lLszv&|GTjF8;?>e&RA*^"
    "`NkmP@dd{Y!v3@Hx&06D7wnlv-g{ymYZ7Znb-foG->Ev=c-Nb6+F3)2;LF{|SxSE=+6xTo$6Rv2DYJC_G5q!l*UqW;G3B@WiT#OPOL0u9zW2_&"
    "^d2AGd$@zc?#r$U*yGKE|MyR~`)-`X?-s(1rQop!PyATOwDtRwcz-i%nyTwIzO;L8Rn&d=bon^1U0*AR3tY!vyTYph#PnEfuj`fc2b*W0SG&T0"
    "CDE)2PxU?ybQAN?HJkK9&_8nC#*gh@RoxitayY3roD#UfuIZ<nxgJEzYy|IyF}9J6d#67~+W~$SM_VRh2V<-KOxas}r8&4CNFH*WYn26)oQ;TE"
    "FtuQ3xE2i3`*MBY_%QJOrT-p&0-tZlTtCJZKf{wH(PoYM!efkO0O#m<h`;g6bU14<W2kl5wvVn4+=Dobgl{9^?-u{sy^uzf;d)W%-s#vGz1W4k"
    "aXDDB_!ZcHjxoX)&%m7G*k?aDU6lMJbAia>A@-idnqcNOa4;H9_>wp-1>Pi}7YuAS$3Oo@*s3S_|DSchaN=gqbGv3m(b1NQz=u;q4bk^e+rjZy"
    "_5K2K{>4)a>Cg(@pJK=xwCc{8TzfG%@}(i=IP2h^hIsvWxf}c5fQNd+L6yjt#-f2A5_eyLf2rgqt0o)o_Cwc&%kF~%!`}E*jWNV|gdv4%7~&i1"
    "{~qZec(WJ{_Rx?!-Aq{?idIBp)kbd@Yh*}LoFNVVG-MAkQ~E<2!#5L4Q;3tzV~KsVd=GrN6R~rhv0St49>03e(}w2oFt({r3^fNMZ<5<Czy~M7"
    "dw;>pC-F1Amno9<i_rVy!GxP=rWt7JgZS?n{318LAE@gcfJbrocR9WH(!ckmH#UytxQ5_&j*@zxu%)_!oBak8qkn_T`Qa?^Fc5xSl_2sRI&cvD"
    "UQg>1=HlYLljL9jpvgx2o2S14qpz`6!|{tIV8CwX>O&{AB{mPDRrcXumATgAkCf`bcxJ;%Kh-y+DjK%a6OpT|K^Q(!{0GkE_l015<DiZ${C@`8"
    "<6rdAUO3jfRz&YHsgBRTz^^xAOWn6(Hu0LQ8>f2gF}X&Q&p8cQebL@?H_>Ct0c@jd1na-QEo-Tq<VL9}#Gt?Dm9F<uF2houQij|dMXu=Y%NvW&"
    "hB226xTH1OWgNL;3^Cqfrlks#ryTtfUz`Dk!-ZuX=$`KI7jdO)Z0lMLZszWJZK-SE`U`YJKKR%Hx5vQ8&3*Rw$m;>1V83pg2c|35aw7iPbcjzy"
    "lk-kuy>=J2)GhLy=);!!jeOY)wrA1x3iZ8aa=iWIV=3?1=NPSPcFeO>cWhgNn5-WHZ`4NzqjzfJKRS=;r0Y~hXR4$4P=SR$b$te$!!bsA`}==g"
    "Pk17)C2>q~&b>6uQg0BVQ^^YpX619(v(qAUZdULt*?L!#O79uWk>Bni_3r*R^Qwr?4)T8oTOB_=K|bNYp1Z%aUz^H0|DgL`fgh{j<5K>;iVfiD"
    "B+hfX9~iI)y-Cb2fuGuuvos&cc?VmnaV~6f$WnR18U66yV0i71UoG`<S4$ONWT^!5p&|*EdJoOl96sFF2Mx-49geZ}`|R52grAhkg=XumYbSO<"
    "e-tyMm41E??Ggn>cR|lq28+w0F&c1=b70>O<egt}yl$lWF0X?NFS3?(!QWQs$CqHsVX(Z*enX-n$<@H=JMY^)RrSAYFGWJgw=a^1R^h!o#N<SB"
    "h%<~cYgMkxnnZv>i}Ki?SLY2$o(P}AW8e8}Ue-XrmwyOPqD$iuS?&GJU4PyRU!yA);CEH9-{x@U&ANEUJEYHUOJ)8_Jf{#Ztqu7Ue4NnQlvN*q"
    "^Y}zy6Er)zry@RD5<aO8)@|MguK`d|#Mc?!a|3M7iqGvslO90tM4}s>@w$EnEg7CXioI&G-lcWD0yt0aCDr{p(!jhX*mDK3x+}<j_Tmy;@8LXk"
    "nD<OH*L41_OH3|>w?22+wNR3o=MTE4_G$kfyDB1kbiRu=n6uL6+;IOo=;pa!gVRH}?zP_;M=AfkPu+{0`Btd}W*)RufuR3tSuX`kN^Jp0mcgyW"
    "uCA>cOl(g00!*yKIt;Q@yzWH_jup^-JemJi7P1f;ZxZ6+BgVOXvMDp;EEV{KI46E@Xe<IN3ZrLlg~J6s;r;%M6%5;juh-`qkM(^O?3$tbz=7{e"
    "z6BffVO(bkT5$d=OZ7z`mmn{`N#1_C8hlHPt;SCmpuzO>d!hdR-P#7a7kd%#w+#6BjCGjnubH|9`)||F`7FV<l|&A)X1XbTXJTyzCwNQF<RUI_"
    "Rv|y&bARie4Vl;(4u}ZCr^y{Q^)*EIY`XoUQo7zlDTCM{mo9n8?jaYT_hpEkqwD_5-LU_tns(piE9i`l-v8|FWxR2$ak;T}Kj$07VobLG-VY*%"
    "Hp4m7^>@{M?R6aszpO~peemGoy!LB9!}TTL=Q3gb`bhUg2HduLk?UUS8#BQPu<9aMF$QdX4W|s@%|&p;8{$a!mam)n-~DmzDn0$j*5rNN`zy-v"
    "|3QPPyjBIDEl->mO0(ZzMyyvwf6l9B?_s=w4@ZLe)3JF1+&%$+zQOwgbRGHkw7!AIi1l&cn6AaGYY8^dH3=BUOa08E?jgtjbxqa`e7XVupTOs8"
    "6|w6#=i#%(&<7{criIDlKj4_*tmTia>s(z!676-4YleWKjfj5-xHyz}`<!+Cj<Gg}N4Im0wrFep472{-797@nbajk%#($dXy3o9SlI#5dF22Gy"
    "CX;8@=O?+C-IpRJ)HchWaI_Gw>1Uq1_<NY@b7qSM^M{FyWIPca>^h|b_}ok4<_zPihdn%;cRZgThAkU1-&cAclCo<_RwEy%Mo!*<Yc9o?biMFj"
    "(H_g&7}5y8yTv-+(d$>&A^Ff^>De?sqGJZ2`7Yp>d7Lu)j3I-*F=VP3G6P>c^@1_sFYAeeShVf)8)$88=0dx+MYG&yUbQ&STKqosG`_VtU3t4$"
    ">Tr}H_phg``e2u@r75j)J0u#Pd-Rndb)quWM$Qux>yWB#opPQrFZ#uh9L*hasIV#1pBVCecAq+y-%?lbk39Mr{=Sw9t7J&2Txb$>r?t+ICGTgd"
    "uxzGSCw!`BD@*-&&6HdC_kyYXE<mo>P^m}cVxzM=WzIm6*J(}}ae_G~8<Ozal(mej=#M^CAl6b@*5KdZVkKQG_A_)Vx^Cb!y~o0oiS14KZWnl&"
    "*C9<8no@o)`n7~1Ti+UJbyMQ%xMX#tQ@&X5mdLIiahx^fCG-7<`IXM$ke8d#Wb4W0@%NR1jBPJt%4$f&7pAl)_d7PnkcnI0sMm`vHKBqj&6xkd"
    "-+gL1aeJd*y1J?Nl{GbG-UL&Iwe_ihoQBlS1uvBWo4+^Y>B<Z>Yp74@=c^`VAs;=Fsk)%Yj~Rv}23hJk(ORjrPYo;JmLu?VLbOvF^)n>6w<(MM"
    "A-9fo%cc-he6zjeBZjmeYRHSu4#{!~O`hgcg>z@B&j|3uJj5INtTnmAXx41QPljAHOj)|eCFe<~?yYl5$OBW#@Vi1)w=@~;l7c-va^OUOEZ^dg"
    "etR7<_OVm)vOX_Z*P-M_%gD#elrbf>kSPPgS(A&VG_7aK_@1V0o9|QO$C&ch2<98>l&o7#xv<_Tx<~Ges$Myf-4LUmrFI=Lq(!tLPr(0QAL1vR"
    "v+FINnv4Ef2xtF>SgH@dKkI17(E65Yx6CQ7LulvOE-4!9l5c)=OO?hBQMVkjv$#{j#yI5u2&c4M;8W*Jaz3<rJG83450IM7I13pvD!`|_D;+W*"
    "n^PuMHzlQ@DZ_tuNXdPs{GQh<-N|P@ENx1=wl2x_)|8=*?fwpf5)HYFAJ6~EDJ7yzIhxCmvE?1oW{5+wVe4;Ncw}p>K<QH7D_<OU$(pkc={D0v"
    "j5_7-;{5%MPd#a2$b&f!DF)eJA!k}#(jhgDIHgc6*0YF9?p$<Abf0X}ykda7|00J(*K*0<Pn?qE^~zUEJ<>UrSk-j_!dy~(xI-#VcS~qlr}+9g"
    "#2D+6luIr-F+W6_oXR2<+U1nlgFKRDuSaIp3z8EFfwDisl&?=a<?EtuN!4G(4)jXX$}X9Z%`NxJcqDd$N5ZRkWK?o4>DkIFzr{GE#z%p2H)o(k"
    "Lm-i?PsTNeOkv%AZ|srK6>iyC8#^?0%gbV3$q6{GDIFrsR2I1q9wOg`hf0HAd}_MeA%kYQ<g;Cz^NClwl?#>&4FcurEU&C7lT8Mv2g>w+Tr&A="
    "kYq^;kZ+mi{z--uI8KZ<aZ0ms`1di76f1)d@&6n-z4HBWLk=+31A9DjpIrIPaFLzFWq1NH*xoIFra0v%U2}GbOPtN!a{gJMtnHpfenro;DQ?Kg"
    "?heVU<rHUiuN-R=AS+Her9)khoVgPuPtLq2Ss&o%^-bwl!zn!nxFn!ypj4Z|8ep%6r2^%b=l~gB&{E+CObHGqJ{O`j$XlYGF|KZgbUdQ#ggIpj"
    "F+5|HM>e9zs#S8ys_UkVIwq1GY)b#cB_X2%WV^Ve+7z#Z<#)=sV260GI_2OQk5rgWJY022%PlTBfX2=`%ONYbxMk|f02$anNX9mCN$1XPS$i&6"
    "rtI;`@QzN|HcxMc_sW3gXd!$ebD2jTHu1>Ym@KkyLw0!-@kY%Xo}q5NKnG0)f9}0eeb6Vr^wV|meCjsqIUH^%g58}f^qx#h^?QVdBtN{G16(>|"
    "sU24=m7K=hnPWulR2A03lo3zfs@)wj-t_{z@f2)Er(Xf@pC;<Q?}lVRc6*7-3J42btKwBYLkjU)3izLtVyT%M;5Ya(6a82Vo9enx*}?Q|<OvV@"
    "nes(1Lmsy^MEBLp`_zzIaBRz^a3A@>oNd;-x)Tuyuz%5`X=l<@;T9R{(Op9Z-^x&p$QS-}gF$GfBb>7?dG)@haAAfa53i%o$Pt#`v(&OR{Gbcx"
    "k|Rfbk*c1h!E5BOiA&xpufr`-ja;(K?U4uI)zmPjc<#I9%1t=sLqp>4rK@3)KGpx0rDEW?%4<xi&<sC=m)9S2NEiIAG&VJ|x#Zbqmv~sy7Gg?0"
    "-A8J$Ple|s2Y{z9lPi^TW~g5MEwy31Ngiy-u*3}I8;{mbAkW%iNXU7X*n@UpUe{yo+F?WRz4)WA)%gW3`Cy4tW)TZfK^f|(>6B`2w{$va%EN8s"
    "c1_=^=@l)tg#7%|c+M5?k(Mu<()NN=cF*(3g2fJ5662Cme~`lsLSLPMpHec_y@r;08^Ibacgcuh#07JY*zJ(_OB<4FyQLD*XL01N(?(dzGtQ?D"
    "Z_QM<d-_yYFv`3VAa7@SrIW{$4=4Fl`8gt$V@x^U-;_4ks?euisWm86sx1tW3A>$A8b9bmj-CF>B?G{g!QiL*C{%XG<&eCk+_D6H9@7W=?sCY@"
    "hAwga?U0cfAIRcu0ivH#=<$c8s&_J_Q$>#)Kj)I9;$A5=jl3($r*@g>^bn`?9`BUzLM#>c!j$U=9kLy5@Du*kv4mTS?+lQF>)diS)FHE;yQTF="
    "mrT3|7rYlBlm2qa!tcGZ<AJ4G)zJOk&{Nw*n$5B6n4QygB6?-0U~p(U+GOW7Lqdu7#^g`U<COaPF!{}8G;a%~OcH`DXp648_j`UrvhsHtv6pWM"
    "IRcudV?nNcR;0~ITYvr!4i?_B"
)

PIV_PAYLOAD_B85 = (
    "c-rmPWmHsK90l;b|JOnU0R=ly!0t}$!0vc<cYxj9-HP4a-QC^YKD!g+`OdvF0|Sgpm%5(oDSVnQ+_mQH{k!|j1)K&z2sDI4ctk)%M1mb6!yZxK"
    "07pcH6P)3KXowD1xFH5&A{JsJ4&ovn;v)eP!X1f_7#{G17m^?;k|8-#ASF^EHPRq0(jh%EAR{s%GqNBnvLQQiASZGmH@uMtd65tKQ2+%|2!&Au"
    "Md5>DD2@^+iBc$yGAN63D31!Lh)Sr8DyWLTPz}{l12s_#wNVFkQ4jUe0FBTXP0<`J&=RfC8ouyD8?;3`v_}VYL??7cS9C*n^gu84Mql(pe+<B2"
    "48drO#{^8o9L&W$%*O&O!eT7JQY^!AtiVdF!fLF+TCBr*Y`{ir!e(s6Hf+aE?7|)##1S0DF&xJUoWv=0x@T|>=WziSaT!-|4cBo4H*p7l;{hJy"
    "IbPr;Ug0&~;4R+aGst92&J;|^R7}IPOvm)hz>Lhq%*?_ZY|Hliv-0X<&Pz|LPheidFdQR{y!<g4Q@)a!t;B5Sb=I7hp4QdCyzb$?$}41ADy%Q2"
    ")s~(3mM{2w>1t@?)kG!M>?_8)1S;zpBDsMWWM~^|&Tu3~DS2Zs7URtRCYdvxifNdR8JLM#m~EBt!f$f9#hmjF!{%<4_FnA6ejHG#AHrc9QqKlj"
    "y%Zw<TexkQy=!j5Lp)M?pWrE;g=$3r-s1y4;uHQ+p7o9hHHKq&Mqornq8%gCo>AyPM@FR+o$118j80d&F(zX%HsdfZ<1+!>nTUz$K~H)y36olN"
    "EwznzLsn*EcJ+qH$z06Me9X@REXcwv!lLwHF&1YzmS;s)Vii_pHCAUW)@3ucU`zV49XqoNyRtj`ay%z+A}7(GlR1S`IgQgfgEKjcvpI)zIgj(X"
    "fD5^pOSqKFxST7vlB>9yYq*x{xSkuhk(;=gTey|mxScz=le@T^d$^bTcz_3ah=+NEM|q6Ld4eZ-il=#o=XjnMc#)TQg;#lv*Lj0Cd7F25m-qRQ"
    "kNJep`HBI2&(8`LMMRTu5?&%mM2RGkC5kwRv$#k!i7svuLt;v7i6e=`Q<6#wNhvubm*kebQc!%Pm=u>1Qc_AuX(=ORrMy&-in3jH$WGZMyJe5;"
    "m3^{b4#+_{B!}gQ9F=2oQclS^xg=NRrref0a!($~6L~A|<fDXX57YiDw0koT^D6V!+DjSUD=6`mgNbjzMr_PhYN2%T-IVwq?D-$4-yi7SqTXcw"
    "Y$)|X=I;fX53u3g&d}~CQN>A_57HiAdG|1T&m>vITMB%G_K?=CrQa}1f2foP@LAZZ|MAYXV8R_j$c|xUJD#CC;ZN~x+VnzZ=eqI|ENdvQ#2T!r"
    "eAi|jWxO8iE9VUj=}p*Ft$cH1=UcJ0+Il~>QTp4dUlM~kmgAIslY8C#3@%c>ExOkzw-&8u%tkL;E%Pn2(+5iFQ|00{->6&fJ7b?e@FPF*ADcUE"
    "r<U42m|oLjyP6fpG91U1c*=4DNht10bYf-NQ@kXJlAX-3omMhPcD3j^jZOEKI^rj7rM+~Jj?zgwOBd-X-K4wpke<>@dMm?E<dwXZH^y3v7D=<y"
    "B5U?q6wN_%)S_xmnzQDjMbn~dZdyz&t`<*Ape5AYwM3ei7AF2r6(6+fzgE1iy`)-ollLFdKEcZSOttL#s++{?Yp!qkCbiQR_ZIb6Y^Z<Am)~Um"
    "$Hk|RG?Ly*dmU*lzTafsT6&OkU3m<{czk8tOUtj$UN;`(+gi6vnCf4q`p!?dck5DhrLjZFG>Oxt6;L<i;EHrXe#%WJ^KWCzUAY%~vyZwl_hWw!"
    ";6M&ivW9RdhjBPZa3n`@G{-1wrd^#J;$|G)X6yCN>y1wm>^Eds3xB5;>WkrOqk%b%_r2v!Z)ssr2YtW0f#X#BzT7>_`_^3st8)*1!!dQw*|^oX"
    "{ZG3VvO|^z`Ku0WGV%|d{t1<?CEMVqqMwLv(R3!i$BCF!`5S&rE<&Ej38U=+>U((vI}g1hdPAJP<JPO6hW_n+LiNu6yPoE){xd@0lT7z>)00h~"
    ")wrv_e*tkAx+n"
)

UP_PAYLOAD_B85 = (
    "c-kCXcOaJE7k`n^x1x+nc9E=z%B*BWM3GUH84^WO$;yl<*(AyiQAi>cWh8qQ6|%~n4g39l?(eVXea1caoX`23bI-lcecr>D*5_GsQz*BxKHfgd"
    "PN5_poAC*nrc%2+vr6`?r%+gpv%aNKC=`abqIpiV6v}BwZW@7ADpl{j+Tp4ND)s27DUBlsg+eVB>Q<*xsUzv0elnXW6fv{NpN2S&F0Ck>SWBT?"
    "w3jP=!bPFX`wSZ8j8my%v;z0aAuoX5LQisqO7)k>;XA&OLU|J&wL$j_m8x1R)62<5p?qHS;#~{5M*d=lhUh4i6B=vV`RA$B2HzK*Je(AY%w*J^"
    "H0Ud|Q?P^v?S~%Cu3xuErJnFBDA%H)P?pZ7n-@U7kS7oAc0TCOE$@-^k4oKa$PwhiOQDF)*C{KpP$(`188>HosnmjvjPgdXuUuf~?CT{eb*=WH"
    "7{g^MHD-E;$vmEu-Y!33i{}Q|a*9Hr#~JsGH~LLf>T_*X)6cML`giLa{p}P=6T_`%w}C6y<I^3su=8N{*NS}Tcik{y<;Dz^I!4(QF+)$G_?L>x"
    "JRYD@C0}S}ME#;tKinDISGs{hk=J!!bLu0N>P~5({j-%qp*=5ETL!)F^yi&8037z1o>ZV2p;9^hY|p#1QYalKyS_$4UaPUp*)hn^_X<A91pJMv"
    "PIz_j19zI8sdLbSW5}AN40?O33jPxKOQpK*yD%NrkAC+&-If4<ssyNx7r_ppfKM-f!Cwo_1Er^Mzm_$;TxgU^b=GfLZ^%HQY-+qyl>|G_{mbQa"
    "*+QYnGM&u%1%ExfCKTWa{dStZm6L_vC_5!Qa)D>bj=c=_&_Bdt?jk)Ch0<&wabya-7#3){(F3{4@>9EOz(3`$*-sPZs8q9&->R)>_jQ1px(a=#"
    "OBYAi0~d9rg+6(lD@L}_P~qRl^$dRNp!YeA0((#JR6F<9ur}no|9gL~4tm<nxbZ~+2lw&7$&ob_O2v#oj}YX)bjsSpK1-$k#}S?_1zbKWbErLo"
    "-X3$^=0=dmr4V(43;LA!UYCkPKkIS~=sx4VlgWRvxxcAY+7($}dbE3YM@vQp^4xcLy$VFUi17cp6gCFD4)|+3l5@3n{ola9Ee-$5eBh_)CY$w4"
    "kQeo5H){`gOJB3*k2mD495}TY3;o|lo($CnZqbRn9!;H8>XXMu93AjnXi1cQ44!j0n~`}WLZJ*C$_{J%Nu|c6oSE(eulC1tp0GeaBhys@dl@N|"
    "z%_MNd;d_WDaB)9k+AcfHsj|4T(>JV_E|GQrDojmioXav>1(U~KH|vosPSa`e-ujP_W^w;#Iv0-b!spCnGn^U&4)NCa#iTx09;O-mX}`(-UTVB"
    "UQ`FqSRM3ObkWcF5thD8;Gx^=U|0+M&;1;>ih{oj$2OSQ<2h}%dnwzXUw`Ul&VR5|gy*qcG~!F|N`MUw{28_2qV)$y?S<>7TVU@W>wlqcxZfG$"
    "s}`{de4*ueQZj|OnfRW|0KXcx>(On5U$^|YVsjDt<m_3Oz64zB^Ipr#uY(`YYzo;8eRPaopKXKOYb&fCB!9`8=dJgG9M;|HwRJfE^7qoy!{G0U"
    "!2}BDB=~>s<%=0Se|?0PBMJ6aSX)OIfS*Zqeg7t5*Bbt(Uml|$ns)(@l7XjSoq9+m;;yrk?l1373S~_6fmtv7acKCnrV9LITNi8cua8Q7re69X"
    "8-7jIjI1vN-rriyj-(+^HSDaoa^y4ejQ6|9cJQS+mzMhm>{s$BwJQdGC3LsG9R^->>;7Y$fIdaR!m>)xPb|<kDFX2k;?Bz}i+Ek+5!%6r^S9yR"
    "ib{yrvp0oz6hYpq$2qS9(5Gr*nU@v)u1x$_t^z*X{MEoyfqoahD`ejoq*66QcPuPIuC<Yu_kP%sK)-4_2D{>QBfju~_q|bF>yP4G`|+^ubHqjZ"
    "?SR5P;LGsgZ0;W5q4u-6+Xl}G8fx1WgQpG8UbX##|I)epf;e&i)IHg%2-yEU+s@Yr`Si3I?Qadl<M*_<o0aJI$Ena&q&sR6&!2)m;8GoC!F?Ke"
    "YtPGp;yu9s?U^rC?T~-{+0(#Q<c;UWbicLHZdY7FUNzcjc^H231x|4e*Bp<7-(G>4o@KyGNAPk<$TkYabLzs(d-z#Q?(dNw;Lm<H7483!&o{1^"
    "MSn#eoG-LFzyKagrtrR-2mXb|YQ0O$6w1e@Q(1K2S<+L9Ap_vLWFlqob_nrm%a&*e{MNDL7`;I|^O&)=@UK*=hWH~f8Q8lfp7qN%@ay#@ZMJKO"
    "Q&-ukk7JNC@QC(N1@!XWHQ;mv_&f?#`6-M%`rnmz?*J!dNNw5fAaE&g{&}(p{_k3&vRNGZxX~Z-myn@QB(k3@TLIt8KNIX0pohbacUF@)vUJ?3"
    "{0v^(Sss5Ik8#9GllLJ7apP|2S!>=%rSfk{H5>yj3j?|Voxpc;v%um7#P_Ei{@z*ehqstisRQ)lT_>LN0(d`j_rJ&jxz~4n6rlqS9#!i+4}&*$"
    "hq?ny5ho{V!rpa?Vca}8GyVX0R;xY|)xkJ5b>Wq*A^h>t(_Nbp22H*4_Id(89V>R;wgYjhXXa+220l7P?K^CR`<rUM`zhnT37c+W3i77UY(YX1"
    "@RS=fwQL73$EKDOmJnwj^L6+sz@zgE4c~=fDpld^NZ26kH3+vo!;E(4RGzdw1&&3kGk*;wDHI<1i}tlYkUu>(FiYZi)_u;z1-zMGntk{c`Rqar"
    "r9Kt*TB}?9tppw$xX$kX5Ak6xId$Q-6dX}{ti28L3)`nyUt+x1yt~utP!E;rS^b1}1ji&RqbtmaHy?)=`!2)Y3v_?EA0h83SpL^B2)uL?$GHpO"
    "hgYNe(}CdK^7h*gpTe(#4bKD`zyr<fzMgBaU+<MsHz(}vi;hiwj`)(<M$wBwyPz?5MkDY&A#b+I7XIro|MPno_>TTGoMu3O`b<K9nrf-kdYh8$"
    "w`APqvCO*-`B6=$`I5mGnH+=L8pyk10|(+$U`~SCx7rT$!~Ic5dKPj`^BxpCgGa9X8u#qr|EhaTg8}gSBY9^*F4&de-thP{@||uStz0a|H_vYU"
    "{srilC!gJ+h`3Sxz`JMze(&7WoU#YcGXziV8ACm0wNw%z20irs#e3dBUw(y?zqg@XsLNSjYv5ee_;CF_<fS~ZE&F_cZ=|74OcHp-IC@Eq6}-6e"
    "==IK9hzm!)1F>mn_uoegNdf3_{y}>QJ^VAc_rF3G^!xMdFK-2mC(CUIIV`{rmzng|9e8f^THY@S=y6$c|K29pU!}HUuYl**`u$~d!u8URvW9;V"
    "pIYbREb4&2*!cM!W6+mrSl_50N4JY!Pp^Sziu3c`<KWrj-vhel@N0aThBApu);s!vo6&Dd!)YIGjORbR^5=SBS8L>At2*rc6T)bsh4Un->w=5u"
    "Uo~f>@Gt!DC{y-z1onCy@t*t)JiU3^LUhnRT(0VQ6P|zgZL%Q>_Gex!GEhW6bXw74Avl+MHhuFfcq`xis<aVy^3K^j-v<7$Jdkqo!F`!vosZ3s"
    "AFf_Uv4`Bsk?SX}LmuDS2e&l^C=`?bXqYL$)4xLYNf>Y!c2H1NhCIr5UjGjm=Ti=CylM@cwGJpbMNgCbA8XT(+iE&HD;&r;v+}?q8}{x{P;3eV"
    "PabCLxn<#;*JPz#6*%>ay;oiWpQe4ZqZ{EL$E_`|T@Y6t*SJ<r0C#$aot3{}kKAdF>z9CggfRPFRUEfB`tk<g7<;sY<1wC_|6G)oP3jY_(UN!Q"
    "=SKfc?RMz1_hMJxAowLZ)1+OAJe}^slpPQG$99H@#^8CGvq@K&p$AtBRZkfG%do`nV~70;?Bhr0VCSK@G<#|E^I_r7LI&bwn&PdmO>qC%uGtR1"
    "{(2^7+K&8Hal+S48FF56&)-=BPcCl0eytz<s;_I=Nku%jwG6FCcu;Q~v*oY_UuVkMa*V+rmx_#eA6!p<nQhgIqixH$$a?hqNJsc&KgLNG=8ON*"
    "kw4TDhQz-?|7(v<Wyd294b=ABF@&C01{c=0Krhp%(g+IX0q4c+bicqa|2=PCi}IWDqNtOr6meRTzu+55>eAgW3RZykFDs_Y)zCk6<bsh0^f0ZN"
    "UDO2s_n7<oeg*Fi3coqrg8tPQs>GvU|NiDZvsC#1a-askD)R8x8E5JV=(~RP#lUyS5B%6cvBCVv+N-YPCH($%iNA0k{9I1^!krfRRr_ZMtv|*w"
    "GwzdtAA!sEY@<&`7*~sq#}?N?4}Im1Kx+WBd^0%zCiKh=zclSl@~K8;;WFarXn2yaCh8QYmmgGhAeS*@cdZa`-@SpkkqdbF%M1Fg;uz-7{<;tC"
    "d^foS-++G^yDoY;gXbNAZ+N88j(dyt4;k3C{(f%!B=i(ku>P|Nb}Wg@EwaFl{G^$7OFS<-y(!=fco!@Frjrr*)I0sZv|7Z$IyR#MKj1qW;h*0G"
    "KXQk-osL32Ynp#^Ods((*~qcqql-#C95lbi7<Sg&U_PqFOy+a>Bh45;BN<bM&S74cGEToWAJ;eD>s_+}@u;<-`Su2!vvfXI3=>6OS4=$e0^^qy"
    "t>?#7GOrNv(4vLBs4??^R_Jf;aaD8|>MX|aypJrf^XDl2{ukf_{|-x!&Coym$x>x0$=mPm-2M#xc+C#66JGhH_$7qH-e#S6?{36xRzZ)vIpW1u"
    "wIE|Rj;#OEJVn6=-d4H-J@|XTn0DVi#1X5ZpI~|i=B<2o@BN^U+>dbk0>~|0ds)36`g?A<7&U}^;k9XV2tUTrkK-DFW56@^nm#=T<mos4sNN3!"
    "4~^58&Vgsb4U85=;B)j@A3G}Y+OY@kHhSW@#LD<@dhpB9oUtV>;9f3NE@=!s_DbB+qToJFAG=B)_+kITza;~4e{^14fUFxl<4P!DgM9aETvzr%"
    "{^Kz&VO{9Caqe=Q2=ughqx4M${!<i)9%ckioa~_z<oS5o4BD^XfUAS~6IS>&dY9XNY2YWcRmmU;aePYhh_4dtkYH@y#{eEaogG;ihrOJ?1JqJ?"
    "z>hC4iV^?rx)VTm7V+<UqW<3m_^iY!qRWSTddl>S=LPuj`tyw!K7dc<O#$O)z|ZPG8mf7)kFU04Oc3$bsc_7v5_&(G;XL66UOClQt-M0q1V){^"
    "PzFD3_%k3Yg}SLiX8qeL*de8J*qR0UB`^h)c)>n8?X5BisMoGBQ{I&US3Bdxn0d%$y5^~R6nf-)%5IMaj<4-6l~zH|UuIIJ=FnU7%fst8;rD-B"
    "r&J#x9;+jG!wS*Ad#>k6Ez~{bKL1qCAisR6+-g(`p2a##8~J0rxcgn_^Ec@6C*1X?1o(J+LM-hT`pxR|$uL8l&k8ZoeL{cg%O6cO+Q573^m{JI"
    "8`eW^gIUC{wF>1%q}}CP8a@Y*UunHM$htso<5o>;Btq%woHfC?&vVjxk0q`vC*RuW06!ET?t7>Szj0mPci#beiQjFH3xu8iCl+1V$o%S1z;j0&"
    "nR(b4T~Nnupw5XT0w0R)Il5xt?mZzBQGxo6Nt?Ph27dY+u{J>xeu)$kFgF7)o+TJM<pJ-(z(yu(@JdPB{6-<-hI3}?`KnSXm1nYmqo2&zS0Ala"
    "f?u1Yx9e%3&J_{SeYp*Bt<1^F?%#m<_AQGu-O$V9jPV+G@YcbiI7_daO7)v$Hv5h|(B<OV{Q!CO(In*>JN)payz%{W*tf8IE{YTWxkuqY><E1)"
    "4yL_)2)|Ox`-SCzy9`CAfd{yLTDVE82K{Nuc^*Y#ei&&Ma5@t0IS){To8X7iu9UV4*yD0XDY^>-f%26U;SHZqx3|8y*^2A?`n3fXkUwZXZDdx$"
    "b(y~t|1E(3Ir5&IKS@2ZrN9^m>i&gwk@w-xuGP8PLd09eycTUR;<NfxHkB2)ZI||;ug3L-P?@C+@PS4%L{=7YC-&8Se+Kfw+PepK9K`w6Epuv~"
    "@Wc7FZqu7!?{cEh)pLTF$Gg6YyaRdnf{w^OfSv~`Zg|HazVsa`-z}n@c938q9pbT=HGOyrb#o=>xrPKX?_-=eJR?M*%u&neWypN2=-I6!z+=6g"
    "*`F|s6Xz(w$A*9}tEj^~8{}P;v=_I;{b?=7T2envo}M1N5BV2|TNi4e_f+qQZ2%925@XW&;wYZ`a=dF<3;gP2;j!2c92Rp9te?ZU%crm})&}vi"
    "-)Pm=4DoW6VbhWZa3AW~`T8{4O=*Wt$f19k15E<A$@pCGd(G?~)a^mrADo5WlU0GgxPWtIxLf)R`rEQ0ZhQ=JVbWTD?gsp!d{!dM8~ROczIB5U"
    "^2)zH5PysQCpQ$dT|+#SRbSM##yBS6r};%vf<j4lS?u739=rB@JN^K1m2qkQogM0vkfYfrB4O9wNB`BagNK7&$y1Z0{)$p^`w#O>x6Kw;4<fHW"
    "jnYwkgLbi#@9sVVZ{&~GNesfyT35@X{lG1_nBB@~FX{yQN>?8AUptw98}6fQZjT#$03Q45?4H&}JYK#U@b@iv^0C(G5y=mh)-=9B;O{Q!NXJ^t"
    "!`*apIlM_-dOYo!0&rK2;@qc*_P?fs->ie(M|5r88be>fo*k2Mkmpj6wT}fnSM|A{Y7BlzzlfOF-a@7BzMOVjpVa@1zh^hWKN`KqmxiDZr^!C+"
    "bj0D-e$K6PkdshrsHcQ_LdQ%(H68K%JZN+AW7sufW2762yn3*T+P(}q_wMhNH%DHT5f5u8^L0CyiiCFf^KL?N(FF3}QljgCF_}M@iLl#&=hFG3"
    "IwH{j&yJWYp70~f$8*Dy;GguC=$BdOKT$XOQzrDX_CA0A3Z8p&-+84T^IY15@X6;Gw_eI;mi~mC?Gsf!;iR6v*tGmX82YK@J<)+b0*7BRX(Mi!"
    "#>yAD;OEt(vMWl!eThytrW<y?OA*S@06((o{Fw=U`#cWKAbhFQ?ftfcWPK;D<l`SQKRfRFQ6K!v(&%RFggm7c0re{2|FB@g)GFj$_DKKHf#Zym"
    "wh%4kv|SH<9)|pWd^W*5747C&>2z#>gS@nQIjQgLoqsy*Lmu2+zC0KH8RM1q1vz%;Uq{z-F&X2xGN*pIHRNB+u3Enxac-8EcTgF)y14}ZsYE_Y"
    "sIm3SL_fi))tvp{VeRpzd$Bkck3M7=0q-)UHspr`$6cCtC^zu@DAR49|G@v)U^=~0__Ij6WKswHnA94IZ@_bB1S@j+f%mt$#hW_F53hG5s;Hpd"
    "s_p66Y3Sj(i>|dD_<dOx>WD@Az}-_!^oR?|Yxf`KB0ilD&=)g(M_s*rpsWYuxP!Fjfl}061%lW0_%W_N&QyI&54%sNhOOO?`oPvl)O!nX=3{!E"
    "aTIptpI)mP2foK1zC-U1elC_zUKa;`OE&9X{Xm^?j+c?{8}iR@(PskB!0+&LyjS4{id?>J@e=GF-pKB;fakYXZrTxr@!`IvaEt=@8K}GAhO9L5"
    "MBSS(CddizdLn6wdP@K9J@1?EsZ@<7);A4^56$2CV`N=dsUgQHgYbIf+MP1+ee;`6Z4LCRv(EU$3-tFivr>BmeC#pM{8|s*_dj2K6%9K|9!;?n"
    "gD+l==Ysv=m+<~U$EMvBN_Tc>R2$l9bXUhGL9fhrMJ^%84^gS{s)XPF3b>V6!N1U+piw%+Ijy*7rZ(`1^4CcE3cN!^d9QgRE&^V3Jubnxb%QZM"
    "s2}-e)5%(uTHx9DEH(8$@IK)y9AS+967IhZ+Yf(nGvrQ$gXbm*RbFcePxW6PU+$+;=~}X!Q%QX#$k(8R>&0ijJl_LeB)xjNMHW1*oS7SV0e|Tm"
    "4xZkN>&0||Dr9~0Hg~Q%S>Jvg`Gl_u<1UZr?^S*1`-pSnoG$dbC>i$66b_NxFLlKY__+kWT0`bDM>VspeIVCFEX+s}*ZtNw?eIms9$-#s5&-W?"
    "`MaiS;TP8{A|*$F&$$G>Dh~LAvaM#u2)Lzu-x-_@Jhr4)4}Ku)1?4)g4}g~je@9*|0B7!@kBJ{eFfaSrZMGicwx?e`^EBkUQ2NwJ-7Y=bAF7Oe"
    "UR>!Q+66rA_gL9H#k`8mA<v=|_I2_OXsyNdx~bJy<UNN0ZC<@Ucr2xGn!XJ9{Vf~5Rs%ij)WRKjVTbRA)%AH8XLhJs(zp@cz332^#5|?DBV14s"
    "^?YNcb8SE3>M2tcjSAw~bkOL61@vu+P+Lpp@%LxW*(Q*AmewBaF7P0y=h%W9^7`@Z^p(ef<DCa@GK!EFZg_L8PXP|8`42Xb_Y*=cy`5vY-t<{m"
    "`Xb^^)?<-bU<+9Xt#Q}~p8C^Q*ibR<(H_dF`w#XezPXYhwvMa|+v|@)eoUdU4-?vjwKkjfA%80{MXP24Z}nMPeJ{+1xq21y?*dQd6T4M@pq-gj"
    "CBGP+?_~QCbQF18|HD<+Jk+r~LHyoiyxbc+U3(PqqQ8BT{V4c1dU%jS9eivqxnMT|`zK!N9I%6(lbOzALg0DX{x~T);Kcs2tMv)4`>;wqCG!H8"
    "os1HGh#O<~=R<&%!Z&i<YYBG09OXFh4&&uh;Xmp9kZX3P_Tp9?M^8Rhe*yinSOXc!`p`ALyzR8;?_eM&nYL5j6f^6-g4|1T3<IB_Z|(;1vtqzi"
    "STy5G4EkAhPL3k;Vk0`XzCW<{VJNNgcHkSi`&^I)o-avs+eq?yxbmlVUhw`?+{kld+)pk!d##7O_Y_ZM+YS4Zj>SyB1D~bcE7p+rkmsp3D!1Wp"
    "4Qa!fztEHJGpo8D+ND@&sc#}UAJf(wz&MgQ_wz+K<ZgAAYP^l>tP3o?WPNUzGN(fv^l~4n`*s@o|21@O`UJlHVUA-D0nQKZ@C96j{|Bqa58Q;I"
    "jN2nR$$Kg)&F{%5;B~Om@=F-WdpkTn3*&N6kVMc!vM#rM;5r?6J^IKgGY|SbqwZ=kfL_rI+LkPMuA1%cum*Un@A_kj75d$NI#Sv~-h(De$Nj-^"
    "MzTw$6aIRvpx#NwwN4&msgr2WUFIlMjd5m2h@q1w_#MkE)0G7Lt!}<m=7N4g53K0pao@O(wp9`G*Cq#V`3=8~U*F@SO4eC*-q5UvJca6@=yKpb"
    "{?{&(7xS7Gn&yxq;G5iY;R2db+by0O97eu+l4sD}gLoNfdXjttyjbYTruW4ChS3zi65t}Lc(~AU06fWNT^ob*{mHA>4#57gCT$-L@Z-O>r2IXw"
    "ZwHscGhO8WL7fSMi@?uF&iR};I_k?6H2Z*fAD3!m@W**4+xAyq5H~Z+mE*rq??nfNeh-CQS^prFpBQJ(`-UF(1n%C^&Gm)ASE}c+%0Kv#BITd{"
    "6369lYg63dKdyLN`ork=>t(f_2QY5tu8Dqq4Dx^8*t<c3%-3&w9kqm<??c}wLU28+-t<fjo=?^u>?_0dqZ!?$eK_ZvJN6ILC2C9GuRih~H#9rz"
    ");t+c|BB701MlR#ey>#I$uzcnwqE#cAU!PkE&9t`ReJag@qOAf?R^a7b1*dA^hZ3@r5{Mvg+I>c+FT^_PQ#q)>!ILfdUI42Bm7H!MBzl4N?{Qb"
    "qGv+?Q}^EUv|-%owwYdIihe_#ZtyiD-;TELKAI1H_HMa-g&R0@813q5K|CDtOY?2QbHe3XZUM+6ocx)hC*bFUIx1_Y(eL$_G_<i~eeQ68gD!ag"
    "Un~1y2gW(`=C|_XeI@gmV(xb2v9BSO+3Ap%$TiV0fcX7z=nj1#?7Q@WN$U=dyW4+G4g;s@T;YE59{R3?>l#}0>t>j7MglysSCVFNBXM@X{a!rm"
    ")*knlAn(6A-!oShkvb^NF8?0<$(cJK%!#^US3{uZLD)UF#~`x+ad_Yzqx(7B|IhHZnjfzJV_&-T7yT5LefC;G|8qxd#Ai?kSRenp_X_0ko0%M-"
    "z@7v3=8Os8P5k$(YhIzf^!qh!55Ply+Kp3WefiCYChk0pr$W2*b#1_x(4(?FL?3$fK$X3~@$Nir!y)*~N+julD)3Uf!+sX<Q;qNB<z#`^Hkx9A"
    "S&;Mg@HgpM@Q9{;qwfOZ!<dexsvi24X^yHe;rg;+eC91Y7icSESr5I$m@?nTlDssflahpdd|K8xc^CQ@iY*MZhCX5RN*@l9^+BWe<vp;=P_$4%"
    "5B>J#C>Kq^j%e*u5oErRS;DH!0l(fzInv*b=f?{-OC@9ci9GILe}}A}M@hTVL#{6Mz1ty-+lQt{)P>>Cc-8!$*P#ECNXH-9u=jUrZ5z>N(uvWB"
    "9X#4`t-V+V^0mURXow*{1XvwYSc85Y)X)3=M83`b@^()Ru0J`K;>`(pvMgd^Qmka(!m?xl#zX3WScgz6mFno8<8mLk`77N2as&PkxtD0P75sbg"
    "d9CA9_(kNor9&j@R;i|^w?-hJWu5hk9Q>VNze|D(`geHtO<zX*k5)a<GKId!d{?X-f$Npm_Z>_jM^x<Zf4d>KMrBR65spFB#sqfo^oLVUfIjfj"
    "&8&|0Cv|#tk}D1Fi@q9t9S=ODqBecoGl=?#d*Um3kGsZpjnWO^aC^-_-zxH6d_}ao2kZ<9?~vFFfBxW=Sf>sB##9qWwj&P;DwXCefEOl(oSCAe"
    "PLF4oNXK>O_L+#IWF6bOq=>9%vsVtYHzJOT_?S$Ekk=}spPny-zvEi3c9L;yYJ72JBjUud>_PPx=x4JtVfg^;`?G6r0uA#0{P^EjS)^{fdh^Em"
    "FH~y8ri!$;u;-IvSiv#)llciBog8q<vp+Al6}+)+zjl@j{@ClQczO!seRIwT?OWKhEw*T+3iX5V<;tml$nUEgWhYgjf4y4rLutg%AN6+?(&(4#"
    "W<w#V6QXJotn;C-!Tz9qe8BUeO<F`7;&yLi!_C{sZyNl4QTNd9#E_fYH2f42k!rjK{JWDfeK!vCV#<PjqY2vO^CkAqA}@@Xh$c-T?wXTNQ_X;r"
    "WnFo72j+*1Lli@O<cEX?wO`+m$8vZ7`@}^@_AlL)N(Ap8t3BiDLVwCTZ)I0-Qz#Q-eo|!Jqio<tQaAi}Ki%WJELs2Fo1CGJ{Az4l<ueZb4QzJl"
    "{e?c4ay6Rn0<X}U+xt_&vodw*ZP$1)FRgfgC<uD6A3S5eANlTMLZ}0oPv<R!)+&*C)vtxE7SQ)mhCq}$cs8fdd2p4yKN!~c-3VNiZUk$61kYo~"
    "Sl3R#Z`)%w7ihp<51lAa8N`M0s!VqX@ajGCO_S997k@q<d5-6dg!eiQ3Q;K81Md>|!oM>!y=8%@<Nv(5mA(V#AGLxUnZOIRF=p#h$m5Ip`;Z&+"
    "1)ehol%1%r`6nVf@*%H#i@x$2#Ot%HFM6&ZQp7}Q&u_H9E5NWU4ICIYS*7UV`hRx{AGJgOPm8o&XAqy?0?Td;BcAT$bk!ycQYaVl-te;l_fNVi"
    "`lOzYGo33S`_e=UG|zm4{)dEfbB^PA3)2s2%)skHFhhF){F_#PC=a(O!mcOd$o`}sbT?JDA<w<qB--W)`xiG<jO627kSUGM7<}aZwX5drUs6Ze"
    "?DPWfHXgqfy$*5n-v)!5r_rzC;42n);D0krBt;y!UtQ%q^%vvJ&Zda4qrkZ&*3%##dhI9<<?{ib3{@t=W#G?WUA}tb$X7Qc8tce=x$KYInaO;B"
    "`jD%>8T^TymG))_KVlZeMYABU*ZNeYE9x(!jY2<1xhNF3eX`B}L4H&suQi$1I6v_=AnT_Uch+Z+eH>izp98+5pV|fe6jAVLx~uuhPQ<H@tVGp0"
    "=<&ta#GBNWK^I)Ygvt0UU1fh3*Lh5~7+wdD?$mX3MnUfm_k!$b=&@A!T=F*b?cTup#tHr#w;TC#1J5gcF`D9oKk~dB_$SaGzo)|kl1FuE$7nq<"
    "4n045=xihGQmox9)CRtC#ogso2L7FEBMnV~>#ee{mMoC#wB<-e2zct!d~Bf?c_+MsTj(FIr_*T^K0$wn>;IL{!(Sq27MsLSe`Vf!<$H|O5kkBN"
    "$-Wd1#fZ<1I38HOp~;1I1Azgmc8Ir{<F$Tqcy7Y}wDohGpS7g-5CH)s9$wwYfa^TRUDeEi_x+kYzZ$Y$ut!uQ0sVisXm%AvoNIm`(o+~A8&cXt"
    "vJrolB5Lbw(e6Xa)Do$~6&+r_$Oga8$t`5WLO;Wm$VXY=fvb{kyEpP1qnJUy0_<<_o}J8u-6acOuY%^(6JIai@_|2}#HtvpNFpzv*eJ~b`~7~%"
    "a7o|+&%5g!o&Yaq?nzY>%r_I7_%D(DQTyq(x`jZ_u0P$$&hU!`{e5FnpZH6p^jX3VvxdgaxzKBWbY=fN6ky{yippxRM`5`?W*L5#Ry5A21Yg(~"
    "Cx1nN$4iVS#vg&dw>^JkDk0AbaW8Ikf_%vr<!dC!d)Uf_>Ois%{r%UmF5qCkY!zWk)+5YbP+y_l>&U5wZ;;!v(6ezP@cXK3HLZ>NKeZWGy5I+U"
    "Mf!{=#CO+$<TL%qw?YdXG9OS!1ovBb>;`|@MeZNyL7Z=VD*WzHAE_^XRTcur!fyG<1>i$9<>ah^zZjYQ??nK|I`iNIWhi9Mua)d&#r>S0#m`oN"
    "_rsjq-%b(!v_!rl{j3RbDlh^*GD%(~v$)>K7kr-BAFN$?s|?qb_Oe+<U_4u1(9rsW__`Ht`br2m?!K&kbq@J!nC0@CRE(ct&%(4@cEO;tiC+%G"
    "Z|Un}TjdaETik{c%)z%y1}$OEq%MnQP4q$Ddb&|w^ga0Cm~rax4De65qIcv!@TKhj`Dzx_*|Ocd3=**Ck6l{=JM7#XQCZs$+-R!K7^*@)cJ;j$"
    "q|SbNbm`&^#E*{Tp=_cr<0%HQ1oSWAUN0mDbtDcwRGL7$EgAg3FX8;Cl#^Bj#+jWT#K|^HN?xAtA06b|S$^6KALyxml7qh)@i}l^)ouq3S=ZRg"
    "_a5=L{YO&5Uf@5-`IQ=ke61T}$Q=s5ec1cj;1lG9bG=+^gZ^LK_}jydxOP_gTN?>IpH5}1yajHDX_k-WLC(d4hJE(H&*xoYjvkKnu0KXhk$0@>"
    "w6?keAGW~CN4@Y@?o1rN6zYpB(sY|oVI16lC(%z1c3#iwlT5|<H+{TXW;gEB7?jhefH$UHoI}rGkH8E2i~#7t?7^%Ni*e_7u(&}X_~ZLuq{Jbz"
    "?=*?a(GdLQ%$ySsBm3rx&&M=_uYqQL!ek%DcxJ$I7V3;LPU$Lk=ymV#t94HiC&q#k3KqMO=MEJrP`i*PuFTtc!k(PB8R_KxO3&$2^>@hr4mC%$"
    "Qt-&>g=`4}smn8@(yAdh<da%b8pbE}PwsVhJE+u`3Gcm1;lHNszh%gNV)cFZPi!IU9}Nw4PcdHPnwK8i1^I9JB3hoqKQ)g&OnnDly4AXAXTcA#"
    "fm9_je>?bEW7Qh-iK^fsyTtF9Cw0f==V5-Dm=TaB4*zAJjAx=?Jd^WU9JEAy@}E2vl>|P}yA~a##ZfnG>6i&{(Tj2PKiP@AXr+8}Bm93UviiIl"
    "c$Bn>{#7&ZTr9g4It4tp7cdEIf?g3f3L3c(_kLTgM^%BNTl+#&3GCbBF?#hZ;>uqAt)dI=j~_~L-H-GBpIVVufOBV+|BV>v(b*&vV}*Pr>;94c"
    "GoCZ!I=*WJc%MEhUj7+zBTlV|wM8C#E3>9e7J1H<Hskpi@+`mYL7qDDo;0<-<qFzUnjC{_!LMST;x+paPdf5!5oCYGyiv_c9pZ6(m*5KnQ3~Zs"
    "yzC~)&+u0S)r}iCex!&T5eIJ?wz|HqK|ca)re_#;pl*7joij%E`HY_wYydva@|9Xes1Kg7t{?73d~iQCx)KOE*_NvwO30&wF`K!rq2H8DqcUBx"
    "?`ybWn(Rk1sY-6!h<=jVf-|#Wmj&mV-tEYz?|F4A=)v!rL+b|vA@A(o;T|va_v@-|egJTsP~-N{CH)K+i;?|EGhAmQ29O6uy#0UvMn0fl=bZZi"
    "dNuE_bz?)nsm^gFX5c0DU*d(w@Yndf2Fp{_Bl!#Bo-wGW7->$$y+<9uDdTLP0e$n%7B-Rh`z2bt>AavvVVYYj$-md`R!f)x&&MSXe+VMq$lDHP"
    "nE=-<p^sk<0?&%?(Q`WR%K;gm+!N5RC3kAnn7mg$f3M^)?7hp_9Jdehipn(~=7M+EKTTgO!}VUPZT82|{`2;f#R2d;^h1jN2lW4iclMtU@LKj3"
    "nlwV3ggjn9cMa{nt*@;-0)38GURD%BJIa$MZD$bwe+@*m?xL=wKii@r4!v@kmIlc_jFL7j>qo$?uW9)vJ>tyr_KvVp)YFdgQ!DR)7w@NYC!Qfb"
    "YybOq$P0PunDxsvI^^w^JFUB!!TS;;gKsb4r;~{h2grV)Q^}pb8*yDsI7delJawjy)(peWwV_5H!suty=VV$-oclWUT3p2QoNF>-91x$f^_<Fy"
    "s0-_d3&zR*oh>sFC%3~N!RNQOl65S-_`YLoWFK(G`CNP8c=KiTxeVmfPT`X)6KLP^kEf3r`J?BdqJtZrzY-LFPzLrpCu^RpC+j5YyvifsVYJrC"
    "zjJ7BHL~Qh7J5`9zNYr#zWB+lX@H+HsrcZ81o8<RXFP{BuCH{YFDK$TYw_V2M)2wR{Dq1q=x=(%q3loa<MF%_Z(*`un{!j^d9)YO9hD;UgPWJR"
    "**2^p@n<1$6@IiU9^(b<ROk1Z%J#TE^?~`71aLC;4Gdz&^Iu%7_qu||oe^1K+34T(M9VHuoCkDv*H|K6o01mZsX&jy#D(r!;Qdx-q0|z`o6hw^"
    "M9%nbX2o>G;VyP7Nh+Spyb@6+i1xMf{6EOLX^D9M^>XOvF>;yy5SiaDj|zkVAMH1PNB2Vi-;Z}mHldx`_)i(~o~1H?v*;S0f8Z#~Er;iCtv{sx"
    "75=PQ5;!7*>xzAceY@em=L4&Xi{M9+)m&L74f&oTbIBiaw!QS7B>RZAITx($gZ)DmbpJAuUvC;}oRr4>)gPgg<a?A^SK1;4)R}vaUYfoK|5b<y"
    "R5F7A(qhsFy`i79(NX^;vR^AXujeu1GR&1bZ4L7F=k$#Ut+4mwuP7T~<nM#x-CSh<U$FW4s#7?6^lDhEBJVl>UG&dJ|DjKsQ%D`x>3@ddCF1x)"
    "Wp#}><PY7en59SjjJJ<mazmcTJUnL1f;{}$uVzLB?K<Q|>Uz=Nra@16arnV`E61}1JTEwPu*M4UQ7zB%wFmL#G|+WX8{=={B+tAv{G2N%uQvzz"
    "$1I;@hO&`;`yE^BL9mJ9BX=Spe`l#069@T@V!%)*8P6B2J{G))_UGD*`aWV@ekFCq+#L6XMOdEx199#pF&%#hdGd)y_AQX}E-fwOJgzraw?x~+"
    "U;EC89~?!Ul|#AOa1DAs@VTEJhjB2BRoGt{@|0@+o!gG<JboP6WPQjW*WfZ)-&Z=qGZln*KNa$~tqpmj+UE?N9rBCuuhh{d*vFz5q(SoBZcpwx"
    "UG(#i-@jHD{phGOO{uLX?^6=z&qL1P4f*MZ;3pGf9-A7nf#N>RnTx1ne$1qcJqAzXDgF_uz~5u#zGv<iDm9Iv!EJ9lmCAnE=y?_Ll1XxoaslwJ"
    "eWW(sj`6pX?yP4s^n9$o=(9rhQ9d<}OGBKnzx)?|3D>_lv7VYmzKHua5cU<<2L*SW^@m>XUk^Kx{g9t}G%QISzs8(ScNTF^HG3!j75Q$*A9=ss"
    "m|xU)X;O92-wrv3j91`q@Daa^Qs5NpSWcsc{-n3`<b>mB#JSH^5a#Gv+cE5ioInSv&>rN;ll=5FcVT~8viUN34?Dp-BR2rNmb|{Z4a4p^OP@M!"
    ")a?y|xdHRwPmE`wEO|em``q^L1K`_u%ymc~e9vh&*Du7pZXZj=)sGlIj-C3oqaOXe=e6dWguc(W>O}8?pB+9_MYJH!H8R`Yrlan$%Q+iu3!F`B"
    "W!J@GT;TB5{dx`gdB1&kCLjD6!k5&)6LRFe!-^Gf+)R~WlZ2g{w%&OcO4gHu{zecyHP^l_Qy}ZVnp?blq5o~U-A^MB=S!8(8V{phnVh-3_XgrA"
    "&*|%C@;w%>nf;nm(8DuX=!px?4L9}&y#TKQ%4|fMkry1f!cED%Da*<2S}OEBHXQnjiuUZU-CvV=`M~tMGbw1780O4;6~_=eH+EJW_3I)B>hL_*"
    "Iu_A+lD{(~!<%sKVZ)JSj{GFpWgR&J93Lf>dp$uNFj#&0_d3*p*QX+nlYI&rzD<5BkpGIlyl@M~C#|UD&-)N}l{T9u+F)l=6#cY5<f=d7TKf~Y"
    "tIiue4McwE-|raPf_h}{I-&bMs9*jSzK!KUyLO!!{#%GgVeX9SHQ>>w;1Y{^vd>a=te6k?Z|N1jGb7{4=-ly0=$DqY>&!j)PseuN-Wc|3x+IUC"
    "K>Lkd`+w~KzdM<lSvpV`C#le6ka?R?X`I7r)CrlpPj-`iMe}aUTb^NF<HOck(ujEZbcD-ZNgR1IeEVYu!uyA^fkx;zZ<yzsK@Iwwr9Vo(dr*A#"
    "+MCP+{?&B;u)zJ9yStx~b%Q!S<ES6VA4l8Qg~TJCq*NY^zl7h@=1Y1`k?)8!bJ}}gmsInXcS6vs$tvgTD)4<geWu0)JV;@26Y4-*A3HI%xsB|%"
    ";Mg&dg}PnljA5h-@HUNDC>cOM8&kd<aS@<U8f8lMHy}Tc)qV4Hg?s}#*}0#Pqj038PZ#{V-utWb0{nAs@9qNyWS{>%g>#~)s||Mhc^`)U14p*g"
    "OCx?m-e^buK|DMi5}@utp5@voLhDcJl5}1pvi_yZQlTn<bCDw_7<GV)K`QNQiMPn(dG?|yh{qd7`#U9I4|R^~iw&OhjS^>&!m<8b=rL8;adltm"
    "l^F1i`97!U-&L}|J1K$|akRf^u+t02;{`n{<UJ&xiBHl=j7tI2bkp0=@11R<zIw<92RdbCl2MO#^M93h03O@dsBCONoXG8x`<jL4{w->^(}ABO"
    "2TkqWP_HYVXgI11oC@4>yE$>*ku|=ONWQ<?t+K}$<3{!7y=%$$Nw!YnazxLvya)Aum`B7~B+xD)o~bHt=M>5Q&-AYIcJSZw7apxBvVT=IS$iCO"
    "Y_QYwBXy6Bh$6=`T)!aZK2|~2M_#u0awC2oiLTa@{d}pJvR8jVf43xolSeWCD|MJx>|RIqDS2+1K;Gk33H(j=V>4RBL@gs9?3UnuxeYix%FWKW"
    "N%q%91a^HzT-}Q>v2X{^s9DNqZ^5n@S*CG8jAsnL<#w%w{ekE2X!fGt+wlW(QqYI0D5<v}$Nj5pRAul{vmncLD+j4_`TBf-Qy}A(26x2amF8>("
    "bND4cy_hor`7__;EO#;bt$nScD}jDLder&`LQf;Jq2$M8pNy-&yB~Pe5UKly7V$M2)cVC3{_-^zzN!PgU)leQQ$t>Q^X%Y$E$HL2N_%-7;<A!w"
    "e&rF_7hCi}asWKOKWpSdzEk9H%c#Fd{5$)B<}3UV)FWz0;{D0`Bf2r*V`%FSrd#k|mz<T}HR#V)d~+>XcRunv`wbWLy70K?(l}XPH`#Y73I4Ty"
    "uYB$V?)Q`%>n?%U?G8g*euK|+)fWzip+76O*A#j5zg@$g^9J&cB2$IA6~>4CjcOO)ARq9rdtbd9eoP8~)bIiJj-_l56UMmqWk7aIB-(MLZFpRP"
    "xGw&^tLZIpmD-p1qXv3yycm-&3%x^rtz375{d`9m!i7=qY`tRR_!@TC(0iI`K;9cWk1Bbbe>!k}!*jBqjZyFYD0rRJ8>6@l{(o1g>^KEpy_i|`"
    "6#>5c&Fwjxq0ik3*Nr*2UnymlM!w@2_cea+20I(Amz+MK4wG%a>(7nnuYD|ZI)r&}!B)*mMer)1>h+md@YiIpt@ClR9+7MsCjvZ0E12(Xg8q>V"
    "8Kvg1uQuz?*cSM!sE#&r8|tydG50;0Wc_Gwqy^be;4f&osfv8BwLtSF4E|EnwRd;Jb@meZAW|o=aeUZ21p6H1-{m$y?vI8pY98<kJW%uN0{kjB"
    "u2K7*%&!bb{;HCFc1{QF%HhAD;v{!6K3?q{+WLgxbeus}ALouW!@oC!zjC*!2Cu-!T^0(?-SCgd)RjMRkT;xa?M`1sr7E-UmS~0lRvvifeZn|k"
    "sGZ@|4E&_;TQqG(UY&_QcCZ`s%<Fw+$GXuklR+uf1NB*Up62(vz~S>K`#Z94x}WLaGY|A*r|4;u0K6g}&ejH!^$#6-YYW8Jf|KIyJ>bzzu~UuX"
    "kjoO>uH=F1f6o0(+(PClVbr(H(Dz+x3w=pH@*O{0_dneKaNjRJ8vW@oMGc?ExFt$EaEVNKPL$ivk?#qOH$B%S-viDxjBAm3-S=BX2W!dq8HX(&"
    "Pb0od%w*q9K%eG`-wHI)^Rk?^nlsLSafEg6hd${~X8FA!r*HdpfkE)&fMvJacHk;lQa*Z*tfQpI^OEmuj$X4;c!K!k3Mw(sgWodu3)k=fuh4np"
    "xQ`^x==J#)VDIGzOW&7)|7MSVngl%ePW?!&E%<#&?Z~4<=pSIpyj6?5MjGZ<CGTe#LKmHP;d&@vhgcZ$Q{=K&EcyQC{mrkUzrlxi#p5n_z#E%z"
    "+3{!K!}0F3DVHJt)FpH4-8i3LG&OcdKl>Cke57Fa>9w|7Q-S0C5d#5P=>7iK^O9xcY37srUY){od9vZ=$AJG<Hr9YUWPe-Bt&VU!f2%i^aTxa3"
    "pUgDyC*Ls)1W!MQy{ZYy?Gj{v+rjL^OBgrq#06B`LR{|rE_L4$cz4Z@POJwH+C0OyCPHtM>24=8@XTH8;Y&W?)4){N>j%4NZ~R!}Mb^7~?}l)|"
    "-l(m9(vIMHZ}I+vFEAdi$jPyj_4fN~X$6j=&UGE!vgtSCbK2sA%!yJe)%=B=0;#tWqjfj_04_o6E7i$&=T`UhcmBckAUgvEF~r|3Hq(sFn6JIB"
    "SW>hDPxLoyk7$CwqUpcZi<9sBU;YWcgFG#mbAsn6@LQdAiZlQYr*0lfyMX+6&CkW^9PA#8zN;07ypd`+Sl>ZI_P@C?-2|Vu9jRwM4E<g&pE~1="
    ">&xyRH@`)`dVYE|hy(V8&05t>f=_xYj$?eN6Ru1#T_E2nw%TiN^Ml=jjlHw(;9vjKH;wDT>-`CzV@@G|y&u@X%Keo}t@F-s(S<!4p|?hO$h_Uu"
    "s-qBfUjOGAW)s+VSzmS0vW-eTu@o6V-cz-UMVdI^N4ejN_lwZCH@Hkn2YU6s-jK2u<NG>=f@OR7Oa2n2zy<Tu3{#&78{{YNi99Ds_>XQv`@1dl"
    "z8{$vahU9ve);R9KlHTIeD6B~KKII1U#=zZy$?@kQ-GJX(!mUpe>ma{hX266)>YOzvY(J`-<c=zu<LsP|DGP`vnMJ!ix>5kS^MXtU1;ZgJ7}RF"
    "a+B+S)sr~it2Dg15_lJ{9hz*0zG44P#E5_o8CHG5+GM|yjD5-#;4mpS!cOu<xx?7W6vXSSTVrSx?iY1zr-K_P%BNR)-a~$6q)_xBOz<PMXp`<B"
    "4www4Q_@h^&9%F&KZg9Ky1`6Q2>6}lx*A&y{jT3~zoAOrUzvqf-cp8t^TRzo5oeqZ%8^HK{hNU3u|3GA40*EDooF{i?=V2{VvCT8+<@_+?NCGw"
    "dGFLyGf)sjzH4#jJXivInxmdN1S1b-RHxM%!SC5y%=fp#?v~b4F>%BL{gJdw9T<Nkgu*kfLjT^WKQjrq|8UFsOEQSlf3~khlMuI!J7?;Y;E$uT"
    "HwOb?k3g@-Pa2#n7Uh`rA}?}(jBUIF-my3AIY9R7)489Zn@9XT3v3cX8Ac6h<|w=gxres$XXL|PIX%IBWn^95$5M@f><jqzks1Pfi}n}>p1}Ce"
    "q~$os1s>FYXZuaQ0~;<^-v1nSIDXN(KMMYQvYsqi0>2L4rP1<)T-{@n3;dAx;pO;NvhV9j%IRFP4s`xW>;wlCh!%Kp{QvvB#N}Q80-smHdv1x5"
    "I@PH;WB@p_3v%1=Lr=%k&pXeeo$)uj;wac}`R4H~d9VMrWID_q_AN-Q7qUlx3g_8wk?)4C3;ojW1J61?x4gLt{8K4a_5$#S8#ndsY244VWw&}x"
    "-Y+TjGm4_0KNlW(G(p~{!QE%cclzTF*MH_gpR#}_Cx618Ag!+t)q(eSAD)r~<cD(lf`3-9_rF(58+PJ;z5lt7hvC<~0eUhC=x=qMVAVU=YhpF!"
    "=m`0jHnuO=wo|F=O$@y5z%P&Xz4p_@b$tWwi`nq=(l-Y6YVtm5O~~bP@;@UQ`$FE6e0QcSne6Wo`x_t)`cjU+eb7X{AJ=9&T`)_ozkWuq1G~jt"
    "4j<|R4h#(48~=ib@@yRE$orTDwZ^!ExNiPQC9V(Gg@(ry$#+c}Jh`UP@XIj^&W*nj?{yjm>Wk2K^fyQMd*rW0?GtXzz`6RBi^wGGaVukLJP#hQ"
    "yp_4{3_Yg%-wl^S-;?*eHJPE9;}I@hvXA@#eeahd<ne$s;R*8H`K!R6QTDhWWuhon0()Gar7#<SR|2Q5q^m*h)m0mN=W)WH2PWT}G450M(9e>6"
    "^lKlegrR<J%V5nS@3&iPch}e<|7|gSRHcG;%vmF2TQQ%!BJ!z}A9$%P1+DVIp8Qe!AWPI|<5n>mulf)t?LmTM-F=Vf@gx!CgB#H!It|DV|NOY8"
    "z5@r&3%fMQ`_cKE&5d=)U-2!4DPFKU(NRTpE97$Y{(elp&wW<xlw*wk=fqi!$bPsXHsv7;;K{6*b}0ckPn-XlI}d)et^ac08u=i6!Ow(_?2C4&"
    "J?(?*JiS-t$@=P9)wdZp5I;RL?wc=w2lS@KQ8s8#D;vC$g8F8SoV}_NjyYmAisXI&{-WisIrMj6o8tZZz&#`EBj0WG>y>)0lB@&#3fNkaLFVVV"
    "zUBVNvmtrYtKHz?s%cWv6!O~7?C(1dk#$JXoob2T%QwfY7_wh-ph&dR4Y;^kf0ipC|5uXMxZ*+95i4?@U&T21p5g3z@|`=~YJ90O&Q)z*{%uCQ"
    "PW{#wx{N$7xxL2k667}Bx?bM~{Y`keHZsB9B5xXnt7M(^ZgBcG_*;6Vs`@?R&9eE>dsf`<q>qnk2Vakrrf$5A`u;=WRW8D}6f3PDHQaAfc*xFA"
    "_G#~XvD+DP(~<-SZQ+kg#yfm2!+%yW_r3|h&;M@siI@SOLc<@|$or>j^4;NlWF0oqNpKGN)J3q38j5y5kEVPmft_63KX3g7PRwf-W=@fHw_4G7"
    "@;+roCt`a%_@L9dR!arrUG5oYx?j-CHul#Ub?|KM#gCcE;Kz5<H&x{S2j~i4W|03U`F!<yXd?7}5K+b(K=y(3*A1OP|8p(%+oUj`?cF9kt&iu="
    "e7X?Hh@-?QdCyMFL&~q&8O>rIAt24{JB#ZxbyJ>39mp#=itA4!{@m|;@)IQA(L{6YZiK&V#Xn0?;2&d~4>9p8<U8)qCN!|SS!*VT>=Uvqu|1s$"
    "e+qHTnQwqS{YQh#zT-Zt;L@H{@*ZyfpdN|eeCCNE@?E6)I@9M1(Dzn2_es#1ny)C$q(c6OrZ;<`1kV|)E1KiOIS14D*|#`f+`6)b>|;MOtJyLL"
    "`^1?!k67c}+`{u{0eEfld;Lf9zW}G@a(SQN`nG*ieq>*cuJKNu9`N+k>1#j8KGW-u4tTWTzIs>bAr17qkT07)0zKLm#VyIWy_#9vl)X&m2{)|+"
    "$@kP>_(PbWholF)MhMwY@-kEBHLf2MF;OJnCB?0o+eyaN#tmjJ<ok2q(`P+GaR0aQawmCzHT7MCX&u=gqc*y^5OKkC?0a}T@K<uRJWuAAO5ZQ<"
    "HG$thfA14-B;Psf?sIc!!Tfi(hOEjrjF(jUHe>K${JF)pI`C!iNDK@4-+|3>;+z3P=+BB-sD~T#xqar3?jes%v=1NaCG*<ZHlw%bH>sFs$5o8u"
    ";>Fx`tKdmSL*Dur^cQaR{7%(g%nOQb(oNA{Ea%&IPcV;(-aVIc4e`1z`2G|x#vj(0$L4J`WF4gMRVewtiLr%(Yoe%&RAax9efatAh2^d&Y&OTb"
    "{r(GnH+?;jOXk11LsxDReV5u2-^U{kUdu*hlJ6?ri~C;%ARcBOis+t0-79%{@jNGZU0lx*tAzQTU@rRy@_$7!*9Oke!VVe5(#`^mZ=LHj1<3zz"
    "IBI`7UI|=&Gd+<=L%))_{vs@pYm;e~y9vj;M;niRLOWFty?{W(Szyn_I3DsH|5nT5A=rO=jbdjG=DA<&-YqJip9__C;YZ2)^|haw)5-t4ILe2("
    "lX_^r|MUv{nVswBVutvLOnGB>3U$Z8jc<-Ey;SOJ)rv+{QeTd|y6TR8PLye@k#obmMTxhtThiA1WjxuJt-q_9)Y~mC43Bxp`_Y;&c^?pW6WN7}"
    "^ROq@+MLpfc99O0J+Z*shM9e>1)l#d`of?H<N3DVjDm8gOWpOSH@*YDkF8Hxk@xSZFK>+JfX8fsN?HoY1O05)?%K%XN#a9&Etuc@*{|*tg6nU8"
    "-25B~J6ASK2Y)5+i56B0ufUG8zE6wO&~J*NvUMGJq~3Nb;yK!9-rKQCzBBe*vySN{c~3CrI!gAZ?E5#XX#jk7ab;S(Bj1<atk3EG|NqDwI(Ha+"
    "8fm?i{R{2K63tnZ(Emk4;g!AM-^9-cl_T&|rkT(Z4_UvbYcL&$ABrb!EqtLzVB@0mOXQm`bF=$h5Qh&})82<8Z=AR?m46uVpz-YXKrHOuqHCAX"
    "3%%|uZx<T{j^6`1SIGC5YMl2)M#**E4-D?88~@GA8IbSGmL%Tr=fe*vV*?ih!E=dRN!y3eU!AJmPQHI*^SDqz=GUXTHDy&~Uu5LUye!$T&UT_X"
    "mF#Pirq6Ok{*3<FHO7Yge^vjK1^GWXxitSht>k||CYm`)(2vF9C&xb+M-(@<R_B4o*J+A336Xtk_nqlmfa@3TQkhopQLTXG94q4gLmI~?hJWPy"
    "P0#DJ$SavIq<F}8<Vmgkj6>k17L%xpCh)v;KJ-5U#Nl<L=L+P1I-bV2aFsysUCWJ{K2S4MJ|j*Z_P#jJrze7b+Ei7#)*&x+(;DuGf}W}}rhN>E"
    "v*T7je?-HN)vb@VUfF~BZ}~wLdH6?GGHpjL{LtKx`zx5N3*Bz<3Iwi7O(oajVSh{ImHe}?<DQV{2zifQpZQz98+!lz9w=~*?2k0;xFZD~+-J_Y"
    "S&4YJ7}Ve%MSiHvdLd*791|}(3kpM@7u&n455kYVX5oG0{g$6^jOBUQ)y?NGPz?V$-D_|q|MRo9F*P_1a(`W5-V}y9FoDwPLxtWEid`=@z;FJ_"
    "Me<}n;DS*^$~7E0JHw*Afk#~5m*^jev!AW@@h5?E_}BREGh4}b3iGuq&?EmE%fB-C>GIR|uX`}im_I$iSqMJfc`P8b0(+b{>r^Ep4uiMF`#r-v"
    "^-*8bGf&8GnHcg+M&6n|9h061e;-_Y%a#N^j?erOnufm5_cebe-<jBTeUH!tKIa{7H{VD9do#0}jv#MriqU^Y_6PfKrR%OB-%||hP9(wK+Kvf7"
    "Kf`~`G2z+|z^}aET7^qEMo7I?%ZHy&b!pOvgSVnIre++dZ>-8HejCC+{yk0Ms_<u2wub-z*LjPFzdr_E2TWyYByjv$I5v8a=zY~YsY(j-Sb00S"
    "PVh1_<nP`_w6CA^;VLEXb2+DjBFR2c7hx-JvLDg!AtevTcGlw@<bC}Qg+uwCWZbT8+MYrFKWGP|nhoq`mF#74NB`G3eX^$D7wsgPD=FmvlZIrr"
    "y#vnF<2NomfqgnOnZG*FFDJ+OE;T&wu}gRMBK(nkxsj86f8lHLIG)UtXaufv_5t7Vb?tl8frnSquc%z`sdu_vEC@JubTm{(3d6s_q0U|4^MxI|"
    "|H&eL9>pdw+YM5wp|n3%1j+j`fwf*Dc>Y1&@yjH?+;ihSo(p@~Ix^y{$$Ip?p6>JDlSk6a?Z&tsz%-OHkM{9m_ik!H55spmB+355TjwN)g@8BX"
    "fn8c;{o~e`=Ee`;>+s-fFC*B0O=-69FPYcdSVSqnujTAz60^u3eH`CDzXiWi^Gv)y2_pZWzyEX*d2L9nC6Me>uy_{JvJQ6J)u`T7MSnH>bF=u#"
    "{;Q4uG>Km<(}sEy$$rlc2Ibcb<a@`|6cPA8W9m^6C;Tz&>*8dFxV&eS)_NZOcxo?1lK-7M_Qm(^AX!hB@(q>7_0Zds-FlF3)p4?B2l#o4W@-8u"
    ";$oR0X6IM(z4z_HwW`SD>}IK>JK@)E>LE!6#Q(|Q>ei?5zv-&eE=~0Rw){i&7Q}InQ^ws2%v%EfxsUOY?`!lQo){b>`+PP|FOc_3+QsK+F)rS^"
    "o1*Xm_gmL9ecFQjN4s2o)tmeu!22lINaFX?!K+WuZ-siuHX)4L16x_okK;OBZ982(cwGD`g}VlIKyUt)ZXfW5mQM5U8^~EV`RN}A*$2G5=d~yB"
    "5ME!{kbrUE^OA$~AK15@GWGHS@XOv18uAhOuQBb85*_sQS{KC2fN_V$(wb!t`eS*2aCQW|*%vd#8IS9KC>E9Kz)xvs!h{lVTjWYTX%9PWf>ytK"
    "fX4@iD%0msN3m-0IFk7@54S^MJp7$*+o{n7d@LS`^(P>I$X#^PAmgASEzd9Ek5nq})6C1{|9zALUS2JL+~-BXuVbL!{JOYuvL3^Ad6f4q{4k=|"
    "s<o5+|DXFkuMO~*c+g^2Q8((QD_xX+@}2C3#QmP&=kBoH%Js-sC9OXFPr>us`yBaBHlm(mXQc52Zpl~71KNPg-<w-~Xu-?#hxU4u^I(1(EFwsU"
    "IF#aCH_MOwxbJ692-$zte4RUh89aZIcAS&U2VMLH98Lqb{Df4|Ug&9HqI{5yOQWB8zYK#n;mm?PizM&ua+y5_J%3Pd?HeQeA_AR$8Y3QQmex(I"
    "${}wtUXdjGPSiy^(k+2suF3xI4P?LiV6;UU#u<Ub!;8BR#|qT;r@6TA6YwUQ{LcYhis;v1GEOw7ZH$3luM92Z^^t#DStE+b`VrUbTZ-iVnp1Yp"
    "#fYoP$BHfI5LYIWF56}x_gLY7|9`(v%d7Lpoa|>dT(#;2kGQAZ^kd=g<{LCI0>DAf!?e%|@!WRi@qtqEzn3CT*GWD1;`rm#KkVfFe6mMA{4Ckj"
    "7XOueANXzN1o?i(tn4{MEaLyE*K0Xl<hic*@!{k<ywHnQft_ftnVf7zCI6F9`OwiG{_XCdt+)srB>q>@b;s5GfB&1()|L`YO-foCN`rRDC?O<7"
    "N+B8)8Yq=Yp+sn^q)?)ehRTZe-e%JN2<85s=llEXKJLBm_v>|DXT8pAoaYfWyi!K_dD)xlebH`g+1UJ>kc000S5<V5e6(?Rxh9^M-MED*N#`DY"
    "d6wtF-<Ts&OIj)4d*rXc9>`;_@r`w_ztMhLz7^jz<r(MR{YdX8ZQ8pS^7h-*`;PLv<D<4)J7E6RdLaLu&c|m>YOis@K6li~7124ScEE{!y6EqQ"
    "OMJk0jO&`3-Pk+w<L@0sY+(nSx4N1rKRHRg%4VGKD}0|SQ+!r&F{R6ea4$Vp@_12R7sr#h9ccH;NB61_!sQ6s@cs+r%u!piisG=8KbAA2kVn{`"
    "ZK`Kz|F3PCUlRD?zSQTC4dv5uvauTp6W*6{*Fm~J9Qi2K3VJ52u+qjF?c{z<Ne%%&L%v03-Ur|F{S-Ir(Y^c#10@fPd+?aYyFtv44m^5Q+W4%f"
    "^6VzOhX<=-<y#52ZvECXUEtR@voO}P81MXY7t!y~ZyV9;k(5`%J0T<(1v|Ph5~kJxLHL}$Z}|}I)McFFV}Rd%lV4+9@t)?H{BP`#i(@pyuZq?Y"
    "Qr$i@E~}ybeA@3V2+evzcu%K_mVP)5IT*+%c2vRc{(SqFNB6=fx}RNm3_ktIx@WQ${e8}oG};ILR{!ws8KCn%X2>B)^pkl)VMz+w6EuxtBb<}l"
    "Dsj%H;MdDaxz20oH`66M-~{w_+At{A0(SS}O6G9m8128@sy_>U<@Bp6O~F6#)lE9jh5vR;ws)sEE4fZfl@oqOOQeWH9{dw<{CZRY?S!~JF`EK^"
    "KQ4)X5dr>=>2KDf`{nChM}p|ykcXVL?t9RE-fhWCA<8$uG=Fdb{A@<Mo(~uFto&5#dkOT{JMW6p9J(*y&Q<<Gj={L^mTpY=1ojdhttRL%s+B*|"
    "5#zb#9w`-p@%?)mv-A+1M@c=CBK!^WYh8w?Nl*P3D6NK`{8uo|Js;~%fsOei53!Ct$!GCd4R-u+V7|h3!n<4<aE|aB&$_wC(ml5NrBPaRZ&F8q"
    "ccnAhtDAJP`HKG16kGDIVIBL}Ah6OG`aRkszGpY&-*?Tp<{svwBg<9RCPBYNH@GeR5AEqatNgA;`Ml1-%4gC4>UY_zkAi=vgP*O|2R}}5E7eoH"
    "`|X<5yBWyw%!f4vzX)e9+-QRCW2>2nG?#*YEBEOubYJ*U62Ih2j6Z4Hr?g4hKWciXA_zWD^&S3ILhE*p{oKZwSL+fL*KVLZ_!^~y?eISlA-to6"
    "?`*Wu`Qs$~fQz=7`vvf~KT^$@@F8BGu^N-acsGq!v`3+TS#J9~vFNAN%Ej3T^yQ``SQBnrBEQi$dGNc?q><|i#?v7kJD>I^)YN`on{CB9L^8te"
    "5avIhU7@E5zlqywRH{La@O~XaXrFteZr4E}ysxmOroe~J%X++d70EB3l(ij!-jvKHThV?e`}Ctwb<jJ9L$vKE<g@IjQ+hP$@PDvyaRA;={!d>k"
    "5ABV=_g~uzzwOxbeIDgKDpy{xA$-HilBbiI7~h;f;d2RJai>AcKYs8-ansN;eY8JcM>NWVaA(abPNk#W{e_j;bg%B>>z0R<=kF}DpP%sg4Ev9k"
    "Ucr2CXb{CtILFLYizlKnt|lq{o0ZVFaJ%pP-w`iZ9#?p#4*TSB%;bFxzpQb2Pvv~f)Ay>rXpQ2zmE7lkX@JkqJJZ#pVV5^oeRZ}&yS@1eu_Bb8"
    "bLx(t8~9;wU2ISH;8T?fE;&G+a?I;n_Y!{DS`+t4#4E|XZxRY2pB-mQG6+xP>$Rf|;h@K_qqS5A`cw8m@)bAvd8e*J{usyEL*IVWIrdx^4pYKs"
    "T{>tZ+l#m;^_l*TbKqC`*t`{2z<1T)WjUj;yFbcfp+V?ZdzXQAJ;uAeqMH2}_@HE)u_73JJdzmBCWGf+^|!P$7cdxq)8@?fK`*1ipEm1(?|~AB"
    "jm7Z1=iOdUg#q}{yvDa|(5uCXZ2tx!=e}@0!48bmE4@r33;vcp(<Mw4eunLy=VmX$5xmt|#);>5L}#$K;xl(ngsuqetZu)|0Nq2p@af@kvWKLW"
    "cNbak86dH&h3=>I#b!UM>;+#J=oQ?C-t6QZS~>&&x%FR6{xRrjVW;9+EsXbyxR3?qgU^(#EuU6oFr-Dq82`}kqZML5^w8hGZD~^6goAAS+B8rZ"
    ">$=v*fA@mErj4U9r_>pY7>DadLhzqOWhMc1KQ;KukrPGWtGBwsOc~~xFO#`P6Tzo}`TRw-bT8%MvQQ<u*JWc?F9A90o*&sv_dp9yF7dkoKeT*%"
    "{m@?M#fGM~ogbmcS=V+w`HgjJc()TL<=^TbJK(U2@E}^J7l=W=v%*>FJJC+rsK%+E@GB>j-)QUxANKa9?lG=MoT#j76^;2~m*K&&(|C_j8Srxx"
    "p8I;cusav>w2@Cbu?N2kUYskm7xD7o+CwW=A|AYTsCc~z#@+XA&|9DKhs)NrR#Co{`mV~=pzF7Uz=6kT=jZjB%t*YKUVd%j7U6^ZT*%1-y?@y0"
    "eB>4U0Pp5+&UDXPaO1q)chJwsDo2*^ZYEP+@!8!@@J+fUUO2Rx$=vE}cR-eK<X6OG`$A7H2=u#KfWES@tj03LQTetR<4O4c<dsF69T2aLuh;A%"
    "{0F|5b2snDd@+BZQSbod_R20(DgyR$IAqU|3-s^nK{>@v$m6$YdG7+W+w#|@>;?4a<|7GycWDOWJO5bJTe{aZXLy$v=v65%Pvk*7<m)4F`U>7p"
    "GIk&CH$fbBb;Lvz<Ivc0AWVet7HqO(6(P6zS>~_S<MZ6^!KN76@3_m+JqL2+c`3s^3OzZM$-A(N*0oJ6yZhU~j~^RSkHY_*>|8b^1iffD*tkIj"
    "{-$Zil7qI;%d<C*3C_WIc-+P3mOxy$UT00#5<c0!kI`kY$8-1ewJo4`!Lsl3DX!i8XvZo|jQd&7hv1!fZsha&f=c+CdlqVD&G09hBP9!CF|KVA"
    "l9RM=cWHQF$x;0N_RqWKt61OptybqFJUxlyYbJle4mf^&(L6)<jn_qdw!t{nFZ!QJ>VdzIs;Op!9?o0omRAhB&5OBmDI0cOlJKjso8}iQ2hZcs"
    "v!p^>m$|UJoHZgHju@xu){1{(;QQpZ^ZOh?|N35`99!^1LOkGK1J)IHAMZO#_qNv_{P}?o`t(6j`0PK>;UT)kYzpl@$q;H*hQIoulfB?4_)+^`"
    "Rxs^v?5}Ct-AU&@AG5ZK^w55txko1KCS%Rr8D;oGX70j1%5xR_vu}X%R1ACHKgwRsVDxUu8oLVlJ7y^GFQfA;8Oc4P=zp@cr^}4O`5$GkAJG2P"
    "^Ue2$==`EdI<g#}s&nk!?Jz!T!ODwyl>bs;vvDE(rd_vN><r;N%ItY90Dd@+l$Nl9pVwrYo$tX<J1;sb#6x%(mcGt)lqZn*i^B}x*M_X#9D(;s"
    "{y4g>!}HvH%h-A`K7S2`r1jAA$9`g_=J0QNlNBm5lovFil&g+-eqf0~{nH7`_fjaA0iWDkxh@`neb`^jIPZ-2Hkf(+Xw-z?czWfU4d!3oIcj@l"
    "5Qn73sByHQz0emHlU;bO)X^=}9rikLaMRH<;Lo`DAwgN_)4YnZ!8+*w*p_v&B^b9)rF#_BDcE<bB_oH%xvD{s6Z$PD9TS=YeW?7eSz<fJ={X^_"
    "_&DrfQ<-x)<@Fl}a))!$`E@bJcOK~d?{`zfmgqlVe{kbz{J(RY#c&t;SL!*k@e1LsE}N4^xK(%FZgka!{EYs6Gx`cUK4KTZ`yAslxNK@T13O)o"
    "){rudaVKQyeW(1}>!usjW+0DaPN4%C(8~w9T(4i@Io+qn!ajrEAoaJ28PN0h^R*j}<9AoK)QBq>|5cyIegg1wj~kfdgnM&(WOzH_ldD?EZlnF!"
    "uMOW*@1Y-)v&MJBpjRPM&NY-Tma|Q-p_A4Hr`wmb!CoU{_r@E7z6Xk_o}Vc{Ex-EO53B<X3~meg5w6z}t;jUG7k|UAz^sMIJk%+(LK%8A*FAT%"
    "270jAB>hkU=ut`gUbTSkZ$Hqw$pw2}!{__rG58Rowb}kY{5wZ<PKh7g^M7tOx0vSZN3m^Ucuvf)_02KxGww*dkO;<E+VyQiBHF*!+^x!~fH-i$"
    "SVJSm7rvCgIR$b%P=Ec21^E3`IN~7>{8O8NRvg_wRe!K{3GLTDDsR~$2)ik|FX#FXdY9|?tm`cJq+dT`Re^rDuqbL|;Quw1y7n7kKfh(OC3L|D"
    "!#STLj>B#=^c);(V3(Udy(tpGynex0V38c&%jzt+@D%=}=jmy|uXyi6(dX5hDer!l=!hKTR<0+pfD7}82-^Z_s!yRg!kI`ox39Mx)qW2B9n{aQ"
    "uAn?J?G0tOA(vg}XQlWMX9pE*IG2v^dk!-BI?=vw*^1KtFhAXVC?GRU_$8Odr|I5x3TLV^?dSRG+dX~>{q9<@iRTjGvg|#{{~B@)Fxegc68-Wi"
    "orz0;-nln3jd&5)pZ_qd;{F`|Imk+f=GXt^jJD3g{%jLWC7tjYvfD)9F8K34<<t%a-DgM^EL=%(tD>VP)o-ZVQNZI0IalV$Pc?!s_Q|YOypWHX"
    "`LAO!w9fg{xf9JY<dQs>M1p^Lt#`x?=$_T1-ytH<3kShSw%?%B^7Z7Q7U=uCpS>*3kmK2&fP))JkF7qjtwZ~F47%&?!~R|_y?c`jcGa@1P(&8r"
    "t4cXf+@t%Erc0Vqp+Bdb4PNRKu2HweCCYd3Xeo}d#(doo&v-u$Io+P>>QaH+woP1;^@D!cR4fit0$(grTBlYa9vEI=w~+9KlItFpOQD~;?dP8>"
    "gT6<#{~r2aJpQf=9)ux|YI4t3CftIHKZ^S)-_=x=>t!3&AF&OM7D2x|_lt@?1$}30w?zhlZ((9ar|914{G2x_Gw<O4#iWmnL2r}B)}_6L-2a&@"
    "H>EsGEA8WP!O(N_dX{(3!8mo+<o=V8*9x2F4{srl+FR=$$HLFBy9oypzRiw2PumjkXGc$rwhrczbrMNo>XfgxW#rZf;`H}}Awj!o-H_&zKzSaX"
    "pF_<#(VyTz_qvO)<MT1re#x-ELzTZLo8W();-lA>z}~tVU;hz7`)U^yhchA9JNHr&r=X9=f2p)sKp!qPedYaxaYomD@6d*y+!!M4P3QEd&R=|Q"
    "O7~M!cQ#gnp4L+pZzC{Hm%pX*-jKib6sNZz>_9jAk*^KtX??uU$QyFL!erH^dJ>~6vb;4hua@lX2{;75yXEO8Ul#D+f6d$|Bh06ry{=wm;Nv|P"
    "pESZdQrl4w{R{N15LvM`8RLqZn!ivP??uFAH_?2Q$8%faCp+PFhVpTP-Xp<7M?)~ah|hN<eL){v#q&!HIu{B)u*VbQ`da&0D;M<M{Vn!V9Dd#Q"
    "4IkGFjLS}BjXBjv>Aw(XOmXT$h2aCV|KySQCx!f-1e?USjgxfFF{b4TecH9Kb~X(0F{gEnMH2MmLypTjy3e@8qi<a_^i)x)t$=XnKJQKTUxNMu"
    "{ngnBhwY5)(jdCu|NaWU#Y>F)i#OMHI!8ORe5pCrOKRva37QXm*!9KLaV_K;-+d|H0`0`+`lt}T;pbJC&a>CS?t8sN^U?2rjVGd%DZkJ}*v)|M"
    "yN6r6)u(&8LF<ka{>a*!x}jfbUNS%E{Tcek{juR@pg7fgdV4Dh&!7Kzd7AJ(?2evzq=oVQ_5V*Yh4PVX!Vl9qRGyfSQzZ0q!&{btbD(=vLN|Ac"
    "aH`yT6h`5P4u8;Gs|f#lP|>w}5c(wO>h@6_@+r`Kcf$&LK0V*6m+};skKgVfKaqY@wr>OUHm>{J=o-SoNqBc_IpJGpNO#J>-qv)7u00HXN!SPY"
    "$Kdn7HP6=5x}9%`^S>UnU!8ozfbJpLT&iGB5Pnd%?A0gePhsw--@ie}-bK2<)1enzO<A_bLZ0&{Ei)-!v$*+4b0F1E(lDrOq4j@>{iEj?r{1QB"
    "5KhQD_f_AsPayEP?p$L-Jiqa$<b%6}`|O~uNcuNubHUu6?q8N?xpzRHedauB_l2C}mp%=$r~4s8q2CE_D(7^n={CF{<^G2Gl5nZov@_^@VA0lG"
    "qiv9Lg?L;7;Ug~CwJLoP=;c1#_nmO!PCWBY5J3Mm7Jrz{&;wSBpksf~ua7iSY?$Iw%M*!@iLS)X>*J79PKfE1&1m0W$ta$1qQxiU6$xLUeXh_6"
    "G1`xP@-L9;K`E_xHbi*+H60xLWuO=KKIuFrRG&-m$#cRNSbj`0hSq=n7f-6BgU^H7x-rY}e^>k(>p|FaskqKggzF6V4bM7s@!8#&$7_M{4196>"
    "U!58gbFLK(yth=1{VUyXJ9T4TAk__G74GQu!#E$v{QS5K@``spC&GsQ-lqy{6K>Pw>Pr)pPpG_N<>X$Pe_qr-T1U7Jp=}wIPpE&-{>?4WYoXLu"
    "O?5LKs%U73fgdBB>o_DauJyh@)2R+p-748&KFpgBbC1k+;`eaY1fwG8o$S3k&x_!n-^egUX}{ys{G|49w38Ch@sH}1T?<<N!2|EjUY04m13H&}"
    "=D$aEqQZpbBfsH$I#>B33&Ned?I}w5rfVJ+=qQ5UA$yG%6Hen-`|UO*u)oRny{eQCHpf)4itg{|9_OCOgFoVtcrpJU#__jtwM+%{`uEBe6{|ph"
    "?|{T7I-lRXy(M}b+B4CVzCr8t@D979+0ZY=nk>Z(4!VzeUMwE`m{j|l^$vQmFFR~Y5#IZ(Ki7>3esOmU--a7t9{OEW9R>X@+FQSj@FV`*9a62w"
    "=g$d^s$HPZt;x}R9_)s%WX|G8pfjs`Qy2%`Q`}@{%Rqc2zc|l&3jLo-Klxe<{<>Xe*CDzOb$+ma$9K>ZdQ_?CC*HT^y#B=m^P{rUe>>=Y#zhO|"
    "mv!K)kC;n!4CT$4Zgq+Qe`CEe$J@a7qn#S#w&>@4w9J9cu$RU1?6Ex1^IzrX50t>}WQ-DT(fzw=r5>fj(1(a!L*t9UFMqe^Qp+gO+2F{I)!_4A"
    "OFy?0Xirq9JD>0u*b6s#(>~VHWN&fG2kPD;^2!{~e~ww562eLNotq9GfW9@{7;U1uGHNFxRZIwH|M9V&16VKX?2*rVgZ0+(>(MtGz}KRQo%dJb"
    "|4ll!H|cY)St;*djBhBuG9Vst@kF?s6rJy`zM*P)68hFKZ*Mr=6Ib#)bE*aO=Cl1cc?9&^EiTX$2R~{@Z#^R1N^XZgJB~qr8vnRHp?Y<E#}}t3"
    "p}!xO2KS3n{3g?4OY!|v9bs)u@5~mqf(JFwn{*YY(<{56m$9W+kK^~!U7hbtq1RWs7u++4etJeIt?0nKcJD0<_bH51;)}j{3*?k)n6QBS14oS0"
    "GV(Xu+XwY29tn8-P$3)qOS0dhME4Dp-&{XO`|QjCJL5pu$?c_zc6}-gMum%ZloOs;HRBifjOTCgyga=X|0hVE)>i)iyn@PmkpD@2?e-+X&)FC7"
    "is~P%)E7wAqx_UcKI?AKc|_31mmB^3zWV0@FTNj;`(V2c&&?bj<_Lg;_`O;uf&#{|sSAs9nS|TOe~I!xBW}enI)^wV$ev?Jo#sPpY1@x<zLI)d"
    "zzXrAUWHI>3iST@r{-muwC}nx$Ix+raDoJn1%MAalPeaELVpwfE;40;kBQcw?Gx!-K3D5eKGoMVU29KyP>LI(#C(((4Bm<{x&2EJpIa|nR0n-{"
    "_xDf01GIm`w?&z7RlPQgHcH{WE5?U4D6ex=&-nKIg$#zMnN`Ck#4o!yGL)#^Rl34+bq)N#c6_;uG4wCOa@8qo&}(C-XIz5#;*PI@2i3JG?ED?^"
    "7Igo|azTsmOLRZ^Ip$zqp55HJX)Wd{_6?&pTfvvpn>u47pm#nG4bDV?FUp%vhFFuoR*o8Z5B*IvS+|VV^U;fiq)yZQk)G{W4?|vws=Hi7mcwp4"
    "rrks!CqCb)WwEeF^&3Nz@4)wu8f@Cb(33OeB_7W3t5=KOvWyE*-b!R>68zz@-3bnBKxgAgKG&1zM=Eh3x*g++b6sf3q<ql4k1Lp%KP{fl?z{_o"
    "%RIZMkMeE2)=&9e0lzpey(nwOx<$U_y#FKE!Lv=1Qqp)%$nfg!0<`14`S<M-*g;{(Z1{e(H+BAIwg7(Dzk9HP?oXetTw;F|@#^eiyR$B^53`TD"
    "$0R`4HmwV#f9XCOGjJK@13heaj=f9!hdaV8c_8<gT<PSmgcl#K&$pTItdf{D%hAt@U$tMnU|(W)rCAq24%Ks4&wUL#k8H7aaKP{X%~85q0X-3A"
    "s&e%~ZWB52;#ALJ(b9V&&tP9$rkXqn7hfqXpH~;}{hQq>s0O+1@ppemcofsT#RECu$AbR6-@I6-9!nkGOt_76xTS-p;O|=*J>UCb|8qZ$Dow-R"
    "&E(&@P4R%>leNj8FuvW_r9_4xcTc~YW0be4>-FWrEzs4^HplTa<ZII>qE2-u8p|*3@dthTMM}OI!(Y2`NCgru#hCc;T*Bd>{%*Xw9{TI=9sPjn"
    "a9rzmF8GU2tKRF;yV1^5MZbtN#EoYy=M5TzfAZfH{U{&LsOwX{J@^}WPg$7oU8`!2-llqxJTZa}$#lM$89vt;_VxK0-^a8;%u{AR!f3tFGJVfz"
    "1bX{&)Afc@$|Dlv=oEq-Ey^;xxCrs4>)XpZbiYD>iEB|A;aPv1YC1=FP#-u%1?m2Uu>ZI@#j7<=irsYnW2|tv4f^h~N{K%me7}--LeU5R@8-GV"
    "Sc>tnyG||(BmB%{Mv^JUar>Uuw**$oPZn+14E`2;3>_!@-GtiG#`&PnuX=Y*7{))dTvSU6_8Po$GD(m0>4m`1JbceDT5wK)?zK9k__3kiReQH~"
    "SE9WmSEZ*Yekf*R52w89`T2Vj_0T@6e{q#M<qxWBpBT`<y4JC)o*jG|WOaW_c%KGFHRart|Nqx>d>7$$EmTR!CcLZq0F6y(hrh$9(+=`-dwu%&"
    "7PSB4s}?KeKdoKQwU9x1fpg}$sX(7Jlw!iD-sPKbj?drrGMQHgwb(vkJ?8(Yf2%6wbFFFPLLmgQqdSMHUP14)I3qQ8LN45KS%)JV&~8IwSpf9+"
    "c}GJU)srb5((rL2T*SpeYYG4Jifd)#M))%?oxXW9-Atx)d}?hM`cp~x>?8&{D?|eNUqK&OD`G{sz|UX9=F3cJehe*sCW!Wa=IHuFgKpO!uVq)#"
    "dcVx(b`<z}J?YOcnon9^Dl!R=@TpT^5@$X1+fktG5cs1}yhobwFnCv1UNV4O_w#)(=*PG%9Piw3qw}E`hgPme|6Gp;5C80deMMd6rF-v|JI!`E"
    "!){cr%Cnq>J~2e&FH=2-z${G_HmWPKq=u#BE0bB}W^v&p_}_PyU84nlVgGQv3E_%t%SnAO3B6fXds#1-;t-CDM;hUmlUcVtq<bqoO*`Cv<M&@a"
    "w(kgsR!;7~M%s66-L13o0rd8ZiS)%;%)=sk7i5n7r8)#>#r<Iqp`pu`UxhrIe1^tCz}Ii<4jnlQJ@TCLPItumZ)@ZaFFVTb6xeWK9PP95E?eOR"
    "zdG!^x`+08a=M<bQGtInuN1m^0{j(Z-gFno^J{LsN^pgKEU}u<bON0tatX_$G0xFMRrz4>iEZyIVKeaQmL!`Lt=B|ydgtB7IM}Z|o$pV10V3h9"
    "RKIlmO<?9>{J-O7rmQ98@~Go*emVHr=bJD;mDVE>_osJ49@+2Y5}(4~ib$pk3nNan>*(pA^;p7%zx#ioolM90J)~#bovdng2*-OnGwU|=!{y@H"
    "KUA0EKq22k!nf!zHG2L6ahcHMg@iQ_lhe=fur06`O=XAByOj6qpS`k@aMFtI9zOtmcw({VWHX(+8_t$~#B(hB=jP5}zKY;GBfx|HJf7KRd?S3`"
    "bDH|Ku-7@^%xm`$hvc-J`T7KQ@W?h{)(re-b9os#gy;JCR%+&h&)m5-Y%ie?zG|VT2*A5)o2lDX*zaa`(O5e7aGKP)ItF=a7!_>eraF_wF2QP$"
    "Uwrzx;kEeW*5}ShCp=a2g;#wsj_op8{O$NXMoeZ>7W~+~y*MI8n({H(^+sr2b^haPX~@m=X=cb}JpWyC&d<l7^UU*=48oJ1_BO0sfbm6N?o%Yc"
    "byz}DU=H;A^Y*YOwC~?nUoW1AIAW{MLd{Rm2d5KLwUMw7V?*JcMxf(+$?G$p@Sd#a@#9VCf3M-GDGm7V_ZJH)E}$Q;^GOPnr~J~v=us@;CbypX"
    "BT4y+88SvY=$@j)k3GuJ7a{+j+UygwPUjNSfxmqr=gr;+dor_giV<JUU}$|1F{gfIMO~kshaUayFFbJyd{u2-Vf_*IEns$ZAI<amLJ29l_+7X!"
    "u4Wef7Djcq@KL_ZrJ`24hts`#=kgrT8}Lho84kUO+gK8lOnB7h8%(WW$KB_qL<0z4DbMxRA<(yq{q`k_lV|6fOhjNIvu4|!KB^Po(lHTr4D+sh"
    "<*_?TlwbJfzc;~<XY9b6tOlxYwQImL0naH_%8n*M4zfpTHL5;9PY=`_^8x+-N-T?<!O!fo->)A6zgdIxed&JpEC2O7s7_*;iInYL#Jjq;ds9-O"
    "2aBg}Diq>-X>&zU0{9@fc#S&M+s%wp+3g8E_nhI^6hquL9HwyN_&3U%8*-+)nr<&`dI*<b-n@(&!pAV0n2@15Z7TQ6DpCoz#-lTn;u@FE_<c_x"
    "XYo1Wnhz-tXVbe-!f$SP{`B-!@N0#d{0SSXbLCJTolN-?VcfjKpsT{Gy^hvJA*&o7lRn0~g<8!4AD``b@W}@AfP+)lIcLaYdy9<A7TE6>xsPpC"
    "@ax<WPJ=#b48{hHk6dxIFL76DJ>ly<{%x>gDdM2Q$&|s%n7`T8-UL^H@5#;smM$3I{DB)gmSWt4V%>hBpugbG<O`}>5#JcJlj@I+cyayG!o1Ys"
    "T{A5UKeqgXehB4P8+=;%j_L%d?XF)c3jXk)5A3J=AoiI<KF=_2e|ODmThZ>>q1m8x!Y8;@@>Wk0>*ti<jq>2v=e6~(32&fugYBIgpqE*DK~@_6"
    "Zt{1Tk}>Vu+U}F-Mf+?T&1@$y-ZjgG48+jCVDS@441;O!|DvW9e17=p@c}1R$}1@U>;^ezpDWrB1Usue{K)YQ#hoH-v@O6a9%C(j2fZEjwdrj_"
    "JL=h?XDiUYt0()`n=}rk?{&LDFJqh29>QHv;<1!r5ROm4)5U?{yTOv=3-74T&4=ilbU$&aW@?NV{L~epldl}0mpXry4w>^)9*9fkV#Ifmyr=H4"
    "QT?mOdZE<bBh#&xgiBK$I50wf<O}EQ$Y08L*>pIbaFdtR1|3wRx`+w-laBaqsBibc8Se!?zFwV5`NsO~WmZ&Ym;ZjN59RlsTIatQ@fwHu8GfoC"
    "bz&-h<ua=G@Mf|m3H>;iTXUzvueK|(CYNAb8OKkJlw<sUeIAO!Xvg0xql#k=U0nEMQw)AAxhXzIb=gw?GK760uO;tQTMMXOZOo(nt>CX}j{g;B"
    "%mb_EaWsn1y3fhtMj7GJ^HiMSgMKv3FG&u8ev4kdEl7DCt29hLY7@?Yn&)~t?>Ex9+jt7?$sIZLejVY<-%32fN_Ybbc4bt5dGl8VF3Q7NA0hUO"
    "@C(ya)IBI4sp#~sw^UcxW_$zZMmm=loZq~O@Fub)iYb5c<I!B}Ovu;FFFcs`1NZPtUGl*EZ^c-|Mf+6D*iVMdkjHj8xqCbDd{3%Y=NSA1PxGGb"
    "QJ8PN4yS~<KyJ#9%~X29M*)_Utn1)^;<0y2ttsC{y}rKz?a2MiNO=c+s9lo2?E?5d=cwm<%6s-#l?c|OdWBE>&j*1|L&>~qmf)+h{pk<W(BsI$"
    "#%H|X|8zpG)M4m1hvmV4)wCWBJ!ql^`CL)=|5Sp0*ZLTJDk9wSFW(~c5Kppb#N?@f-?BAt+l8PfKejTe-oPJL%ntvgI;Tynf{6^+z1e-yBr}Tp"
    "cdO+{!0vL|vbIivUIFbqTe`o<a<lvy&1W(JY{mQO{P;z356xTYb3RCqf}Wh*0tSQbLr7@lKBse$k>Uf3;8)(fyg#ZgM>uoII<yb!I^M&X3x97d"
    "@$w7ZfB3=kVEh8~()vWx3S;Qa%k#XiXubWVH(94r7JgT;oQv><R|Xw$ro6j`qK2&Pv>&^uVzC4G_@l7+hceZ%`2E0x6a1UXa6Llz!jfi^4swCc"
    "`#STIr7_>gu@6jngD-#LbO-<9J>h?IUmv7;NxxW1ToHdgGjp!!qy3;6TNcWTw?8q(HHqi;cz?Z3_w=@@zVD$r<Zi|$;RDcvN0U}#`dBX?%P2{r"
    "a~6|5#SzMg>+O<X+R?e)ymNIM8>t<eb7!?NE^&$X8}q=AKMVy$Q_#2HR&P!O#*<-LccP4q?mPEyQ$jrTSzog$4)4FoD6s5CyrKO_ub~lgt-G>j"
    "UKYk<p<fv9Ky}mHejae-CEOT8u0NE2`ef!z8SF#mAa~mqI!92*^R>r&d&0YzC6MEGL(e)P_|4m1wQ+R+GEVyy=Rca~6t=QBkRMB^s5~VGx-H+v"
    "Mq`{S|J#;E_w@s+CbV1d{LH78J=+i`2>yC6;E(YH%P4X>K~8olt8e<#J<4I_6I9QjmbJ<(1bW6|BY%D;<v}e;<0HKK*Jsbij{PLRuex{|`Xte{"
    "Wt{R5oAo!&C;UD2stgA0FJ*f7oR0zB4d0&Z`ayUJ?ro#N`0nJ8szc|L;+^r=Pr@G3b5<YmfZkeGJ!Q9~c>iMgju!C2?AaLaakQt|SafL-<<IQ3"
    "@1pud6A7bbvgkKoBF>)bXKb#&zWNjV-=zN2ahNY7;O62`s`q#K_~U7I&~g3Vn3XZ)pP8)d$F9g=TvUJWN%;iv@s`;(w2$-NS+xxlNQHrcr!&>V"
    "81hK*rhA8R-ZMhr+gj6l;b6k6H2Rp>KsfV4y&_oVGR#bte0M^-JW~5l(S6~doFAIrbUxyL;$0r-t{A(2^#I)qV~OCB1KlPs9s3B^>+P>8hdcN`"
    "B4he*G5i4g0n63<X`kyS!<>bFkNH<B3_6<Z?Vpq1kO?dcY(~FpY!3K4fq(mFeUz5t_fPKGcC}RRIrmM84}QPX<tkte{e9h5_C_1ylWl2Un@RW_"
    ">(dx*q<5cAj>X`;bsGOUQl99IpGSvCAA{xJhmC^HVPl=6;<}jcf1azLde7DB*Bj~HPV{aa#g@;6ciMV;R+4Z-jzm%(qjvXQ7XjGYsa@7XtaQ(F"
    "h4j}&;Jd15^O@g}-y!xOL#jLImFA!51ii~ndwOd(<STl4cJLnBxqALJe;e#iFQhNs6rUwamd4Zi_buD)%Oz<4m$4fAH~77A;mNv}@Y9l^`C?4M"
    "2mQThwFLZ4#80y&%W1tDca^moaod%4&z--h;1AC$Hp0>O&bZb@=TplfoxM-vc`KKR#k7u!Not!*^_Go%JvFbwf4ZEDXs&}Ea;5rTsD@n^_H3A?"
    "e7dw>vo2iCOy>H|>0dj^-u+(dUWWe&+pe#+8gd`FedoVfninTzkK1d(Pjf38EQZ|J>*ORUe`=fAdC%;n3`UgUpj|BV`;hm@#6tWpK6JUAPl>_E"
    "HCwzk0prnKWU_lF#VLF4oV9^pGrX|szXkBWN;!*FD9_s`)>oBq`MPq_(hlQ$fzG>eIm$0M`a0(c<S(N<E=TxNhi6=xZs55HdHWr2vHlq|+~?v3"
    "I_hWdJc<K9PK$4d6UO-M%76Wh2VcHi{oZDR-zR(uv`W#x={JuNs!Q2#+Wl7_{lv#@-sK0rhuGJRX2Y=lz8zXdWjeX@WR_8Vkk}{PTvx&GyT>^`"
    "2je+Q@1E#w@MkrAA~Q$m{ssSrrOPqip?zK9QqY5Q5>>8*kEZ%{cjrpj>(jZ%wz(6|*)4_##k0x>?qp~o&R(zSl_3WIBC$e7MhpBGC_3ojO8KXn"
    "!)*tlXTz=x^)9MEpV?*Y`-SQt*Y+6V`(vG-8&lCP?|=ESbPs!pk>v>0#r_)_^x!Jw-7;G9pAG!(a~0bM<geWZ=T(2l@4-$i2BM%V@821fYvAAK"
    ")c^QLFwT4V4_ptyKg=!MG5!U5y-z-Ni3RLfe4*Uw4frm1WowBg{OEk|MmY=UuS&hzpG$-rD!T50AnlKZ^GR+4pVCy8l~X?K#Buw<8?YC>u&FmY"
    "@c;WwaixvuSH{DD-LL`U;D7HzxNJ4!bJpDiUBmY@?z|zq)EoUr!`bP+X3I3yuX7hMw)Zz?Fr)*%^4OvMvR!;>(`c8o+djV({G1UCVP=3nw%axZ"
    "gwHvuFi+kN@z}OZ2_8Yv!D+{6xrBa7%0BcjAv|B>)*YL{mld0C_qakIqxAUnK0*I$Tcy>z>3%0acYYW6QYB@nJBW5F+c(s|BOGj-x_&9bC3&&e"
    "?-uM}R6F763HS+l{>(GtphvZ)fmH|g;-_fh{<$6T;lZLatyrHO{E@!y7~QW?HC8Rgxa>FXD0PP(t}oiHQVO|OEqU;l@_WMeY)$xxb)T$m)+HXa"
    "^VCSgmIaQtWO#Ea;Xw6sIWpZqzwdz84Ar$*`Ji3s6Y1SHzaxapwYJ!HY!Y-vb3Y4arMl$O4l+5A)03IXR^rFUS=Jkb=kSC_sOdHQ(xjuw>j?DY"
    "%-ziT9elD$OaA@<-!<m`5@cZf0k7H?PlLbW+pABmsmHooXuISS=v_3Y=<EO#^7b}SgU6JA;5L4h0s3yHEUbuxezrUj8YcWwUAtrnW7wr=0(0GI"
    "+Ltycm#_Lweqpk@j^>TQKY>MvI|J@2zuE^wyFBXaOE~!79bR$JJ*J;$m449tuugZPKT;a@TE8b*74qqCk}r4$dGU`A&d`01Z<puF?*kncFV^$P"
    "(0MpBg}I387_P~WsRG|qL^ba4uV65KKU&<}2fP008sSCjO76#Fb`J1UtA$T6Q$b(!0E;l)AN{u9DgVVh!cVc4sYm>2e^~RtKJ<TcNZ?p0{EMf^"
    "51mlLznx4eISl%b9t*lcb-~&4*t8B2PWDdAKa{_s`O5lPIplKh&Dud-@YT*DbQRUZdA(rlR1V^o6B<XwPC{N$HqE!k5HIpgdp)B4CW$!ZJMvVQ"
    "{Mb*qbF|(MR52``qWqtxb6fHL>|ma99_YBisr@#B_RmiT)=I;!)-CuvuoL|AJk7m86@2JFZa%F}d4&BbHG3#;dF|JibU!;Vq-c>o>}b-9wcr-k"
    "byYK6mQ+V*@o~*vv@e$(T6Fj=-TU|9a-nl0#;dg>grmhQFKi~fu3RUkZ9C-nqH*5gW#IEFKmSguXZdFN+JI*8v6^-Ny?yiH-;_7Y)BaQ<H)CQI"
    "<fGu1ZbbKh?!0_6EQx;31`lxu(>=Hb%_26$;WasXsjLU%vBHNPkEyPi^*bj6y62n`IPwwWdsrB<ZBU4Cz)H_(Ll1WziEA70!2FYbzT_YL;J@EJ"
    "#k1&lsL+|U594ec)QzU~>ck<v{PoaxrQYItap<i~<NcF#t}MJvF<l7sxOELwQ~k^J?&mZ=z`qp;TDKiVd~oOAK7MgJM-VyAC4~RgdhQ(10KLXe"
    "zlJCu$B?gG^9KB*;e%OeAK1&8m(lq`@B^-OttAh^r)Hx+7n7jByJC%uUQ^wPAik<R@Mn9%DNZ_{)e$TdRK`3WeeJ7$HuV3TaBCdZO&dxVsIG^9"
    "xe=EVEQj#~3|z4JM|D~MIqo|FJB|^~(x7$F>al=%MbH!7bc5)6jK`j}K&GGa#tj3%=i>WLAI{TFu#fuJraoriTcJ>s9qmUHPdK&CLXXV9D&_fs"
    "FAuMBH8o;B-&f1g$OE}%s!qI0pnS!{!EL;d+sZ<LT^dxUMI+8p{|nW<6}#*UIzy`5EW#m&PnXh9Q@y61V+vLJ@`wW@(o71mo)}LM9oPpy_~DP_"
    "`jv(ZMo?F^I;~TpZueXGL9QxV<1Tm6u5Wp%?`zBlu@3SpUqOF`FY~P5i1yp7?~f|cK2O;VN6NEo*;g9(3iO(&D3u)|eCbmuM&a-?*>55l2Oy_="
    "E#j;Kpj%YTdo~LHuadj*GYj$5Jpm<FcEmGp@0QN<p*pV{#48DR=I>7XGg}GYV!tul;!(<b89h(<j2aU2%1A#9_>!hR;CtkglegRkm`q7tX-;<V"
    "E%?Xzllho$l_uZYd%=$07cbP<O?Bn(9ddgBKjUg6@tzg^`fXyJ?ZNxE1f8Z<L!J*U{Ox{&PIH;|EmH7{VmjMKzfe8GZy#a`V4ptkauj2z9>RJb"
    "1F9>%uuLsI7r$RKs;r%a+!VZCEi4D0UM%`HO?bnv#@vQyU?;CQj4y1!bIm1#>Vz|1yo#^77koc8d0LV3EUrJ^&wBxKe4Zchpb>Pd_v9Tj#QTS~"
    "-BHtrKQyv&I!^of@=FgFT&4Rrky|z;LJoCxZC$32Q|0S*pDWSMy0v-AeBk52c%#96#G$3jDlQOSddNVr)?CPCsp}c}QrMT!mnEK^=;x;bf29n5"
    "SH4*GTm;WqT4qi%;pb$A!X}-tUR-xQXUTQwGw)KL8`r?!sRD<`6}0d8!F8ep^WqnWmVzzN`=>7)$IpNczig>Tw)l)6p1X-~7*Fn6aC8sljo-CP"
    "p?zYXMf=M*2uJEtMpHiI_iKN(C+$D5U#R{|_Y~Fkv}O_ftZMzZHu)(Jxj}<s(5cWiUgrWoc5G?Kc6GepR=x5G#mkAl=A1W4Pd_qV)qwt&4aRq="
    "-s_5Whc23+zm3=B7(C$9@YPwjNZ2<^t3cOx_`!Dvm!GG)voABhaOI#Kso)Ye+Asf<l-Ee-L356rccA?$3Agoulo!g<B=SNFex=q~VX^`C>*VzN"
    "Mi1fmg$pPK!ym4fw;R;KdzR}0IJeThpHmkNs|nYAKOaBUY4pG4*G2d^#gfl!%c(9kYg^wl=)<O~fk)ONUcIi)8+sdb|J!K8m5p{pk6t@b4!_`j"
    "!Lnu=ev&`aZaLl8pJ%n_jVjflHi!wP{pe6zvB6{TXObhIZQ9{qPZi%U<;43d0y^}rfxnZV@)X>_uh7FcS1AylU$F1zKFIsp=4Xk7o3X%=)9WYb"
    "QP}n)p$p^vER}wZ@|yNXN95jz-mMICe@i&tx;NY!KA?YtM7_P$kawK#gLXx<w<Ggfkrn89IKInT3;r?9YqIGMo=?8Y(efXir;6SFO?V+Ldb8P7"
    "cT3*#n>g8(f2r+4G0=IMBge}W_ObK8@eyB)fA8ABFctU{&)(<Nt@vy!{pU~f%RYnaFP~8UT<L>!Iv+mno;EjD4)e}%oZ}q$=XKd-Grjo#dS$!B"
    "1I)XT|H9U^gDx|hvAwMLJm@UyMS0J?H8H-FcjTaWsha8<HHq(>h(LT0va?N>=I@)TwkE5fkKXwWcB>%Q4af2v?^AxInM;ix^vR(-se}#B>xLW@"
    "-VA=l`6^7f{-S!%TU>~L^^%-_DL(G*jL<iQeCOVJ`PTq?!<I8X{0{H!+qQBa)!{QXc%>Cd>$W*LFDgJ^q43RY(pyhA|GoC;SD&@nhw?1L#PW2m"
    "!R~k3P4u+kch&4o1HWK@zGsiThyuM{$C#I{;<>5qLLWxZz5|b*_j=GV^SSTfM#^*M4@#_u-Ile_Exijpxg|9>>IU@fpX7S0LR!E4k}qc>F6Z3W"
    "+jkIh*`R#1mGZQ<PMLe(2cJYk)Fan`Z@)(VvgqTxP@uZjA;>Lbm&D&H*!7a2f^U6jU*M<C*6W~W_2Y}*=R<DowMF-w@O;^xu$#-UUKt&d2zUd1"
    "kQC5ZYC&~V(~h2|`sIx*o)dxiKWpa;N!kyxshRRtguVw^oDEz8xwn7hQXw3`ovCcEzM@^JUr()Lz`y((W@?0&{AqnxxC-?7xHIc&9r)F%vsv}~"
    ";s5x08k|`1f8*VNj&StXa?>(b7kb`t;mCR(eBYBarPKlY+1z<Kpa|{n&xp&Ua}lrS+6n(rp6!|H<I;%BbtWo8s`1{7e%7(ASSOTCeOlN+`AN^r"
    "8MKaUlS&h!yvd(&r#JS{z4SI|T{Zl!#d@N8E+*1dQL#cn7>AnVyVD}zvyfEU{YLP~lFg`Y4!-vuUh20Cb~V@VT%;ME>p!6819M^8E^2ty34QSP"
    "ch=iP=kaq=3m#IQ>j9R2+V>vZs=Ue(dbhEqK(7z&_09;6wd1>SgMJ3>%f!S4byI!&_WFX-RJ^y>X2n9n4SIA?rjFV#kCJj^!}F<~PZn;aedtH7"
    "Uuj<_Y7JY)4(M-V%H4Yu@14vLlkdgv3tbNGb%%c$b_wck2me+!{Mnm^cw5E$qSa;06Hi6_8zZ0(aY7%j6aG=|mvf>oA^&W)G4~IU^S8RmGj)*j"
    "_g%|!sjletqNi;XcQ>yyY^43@T~13phVWfUA<dNX6gjQr9}7U<x{^}-wC~V${B=CtA9!CmV?(%!wdc2;ID~dM*+VbVx!8w|nFr^A|DQt5|GcL2"
    "X5Gi`Ef_~NM-X+-a16duPB=vI2Nb#s(Vw@C<b8SAUqO9`dOr)r;ltcRXh*IzZy)7J|LkNhC!C0e$Im`eU7OVD!S^)pci4>WV}X5%Fz+_gy#<qF"
    "Z!{>Mp|GXsC)Jl-9l70O0DQfXIxk-j{hX~yQlxT?!DT&)12o^wS7zBxcxd8pMyZ}%VSuJ_KR(^!O|Dbi&2_BDit3I|=KkoV`>&Z^tk0Lzxwq@;"
    "1>NZPbfIqeKG0Vn@6ky4L>3iil5!A-RB|Z&BRpiMifrpg(5If~lI>R@2Wf-Ic(NBYm0nXZ=$l9U=U}QUS9?hIpgHvRM5kL#9pWqBEY?4&@SA!8"
    "*JR~jPYR2_zK&YWVDvm3I4lgij1ZPzPB>DE${GeHunT3z*|fx^(2L~HjZ{bMWlr(TPUuHQp}#rRnR80)_86e~t=MAgx@sn~OV<3G5cqg!zTUJp"
    "=oj~_nf!*&jt60^d7x8<zsP(M<^kov740?9Zw<Chmb8A)p9s`;M%<U>Jyt<}+T_Yb`4+-qaQAhf^UO-~&{_uKlduB?(plht;O|2-DU^3xr5W)Z"
    "eAZ|E^Kl!VpZ!|$=D`}!CCRTo3A*B1&x!L8PU=W%7v1w}&6gb`ys0nyA6`y=$7Fi9U0&u1yYX<-@>QogN~<$ho**27OYS+LSkLq^Y|_qvuKl`&"
    "9j|FWqKii;75Zv(vGpOsKjzZ!35Trkec=+H`|Ailbf>n`V<zFZ@vymr-+FURt!N+PNk~bc7k)oJv*uMB^i8mc!@(5a6Q#MAzN7nx?LNZ((D$@="
    "vTyIBf6sdvo`k<GV4!GAc~!fA#B~+YKKF;QExSq2Si9nCz*jx_koPAEr)E)oHKs|%gL}mfUFe+2TKb6+;q4vGm7#nW?Y+Y1Y2LY1WU~J}{vI}G"
    "o|>il*v`M_9KiplmZkVzVA6f`fpZRIR~9Na=)BY0dfcv#l?oyB9%Z9E&DV_)7pQ(sLd=3R!u?UYQNNsU0B<v6D9(zka1SCJ4iD>T!;@(D*NO5s"
    "iG+7#RjKBR_V+j5ybZU_h^V{Uzn$vGz5lO_a4}AuS56|_z5Y(Syfm~Q9(I3DJ-)xscIwfDK6XWOKBIfAdpTK>#n4`#RrZJ;;UJnyPVl0?EBljL"
    "3Ge5yqf(b9_%*F+BTjKJi^$`bYe3iA1%95HRJWn={>?Ou<D~C!Gu46OS<GQ2gLQ%}dwm??jyVgDh+YFd>qZ}0LhTtN<y->qK}QK|R@7^J&S&fr"
    "fE#7Zh`w;8@+~?wEBcM`ecl_{378e*Bzqfet1;T@DkFsmm+*3JJ(gh%Qz>^rSA6oCB;25V%sXCR#9<E1s~UoC#E+LzL9g!9x#77E^B06Cd?0BB"
    ")Q%}#aJ}yn`K1Dux;MlRYvZh3>fdTb9kml96j(>sk{k^-9i;p}8Kv5Ou!~Xeu+N3ocZEVTGZbfY-|>%zn`Q>BvKyp0_I~)&A-Yc=zG=}L(wjzx"
    "U?sg5-?^8!m*TfOwz1?-HTXP)o2g8MM@p_HzAw(s^CNl&v|DX3O)|Umd=3zN%e)mC6b3RISh=VyI>WN(PSX{9N*F7IQr<{e@x@&b2jilR?>9Ys"
    "hS_*H)A%RZ@{ew15bhddE#XUhc)U13^yCcR=qLIsUO!(%>DDawv%b?fi+K)FdJ&_yd*4GUgQ%FOy|oF?Ee<lsp?k+_!3zoIl5y13u$@6=5<f+p"
    "#NSM*?ZJ!a)9qBn%>Ry=IbKZD_eJSab!0AEAND<==Xck163i$w)$y7KJvU%L)u<r<k2C-K6uv^nfVf-j|3Ci^^@A90"
)


# ==============================================================================
# SHARED EXACT-INTEGER STRICT POSITIVE DEFINITENESS VERIFIER
# ==============================================================================
def verify_pd_exact(A_int, start_exp=6):
    """Prove exact symmetric integer matrix A_int is strictly positive definite.

    Uses floating-point Cholesky of (A_int/sc - mu*I) ONLY as an untrusted hint
    to construct an exact integer lower-triangular factor Li, then verifies in
    100% exact Python integer arithmetic that
        R = Q_c^2 * A_int - Li * Li^T
    has strictly positive diagonal entries and is strictly diagonally dominant
    (R[i][i] > sum_{j != i} |R[i][j]| for every row i). By the Gershgorin
    circle theorem, R > 0 and therefore A_int = (Li * Li^T + R) / Q_c^2 > 0.
    """
    d = len(A_int)
    if d == 0:
        return True
    if d == 1:
        return A_int[0][0] > 0
    mx = max(abs(A_int[i][i]) for i in range(d))
    if mx == 0:
        return False
    sc = float(mx)
    Af = [[A_int[i][j] / sc for j in range(d)] for i in range(d)]

    Lf_good = None
    exps = list(range(start_exp, 14)) + list(range(3, start_exp))
    for exp in exps:
        mu = 10.0 ** (-exp)
        Lf = [[0.0] * (i + 1) for i in range(d)]
        ok = True
        for i in range(d):
            li = Lf[i]
            ai = Af[i]
            for j in range(i):
                lj = Lf[j]
                li[j] = (ai[j] - sum(map(mul, li[:j], lj))) / lj[j]
            s = (ai[i] - mu) - sum(map(mul, li[:i], li[:i]))
            if s <= 0.0:
                ok = False
                break
            li[i] = math.sqrt(s)
        if ok:
            Lf_good = Lf
            break
    if Lf_good is None:
        return False

    Q_c = 10**10
    Q2 = Q_c * Q_c
    sf = Q_c * math.sqrt(sc)
    Li = [[int(round(Lf_good[i][j] * sf)) for j in range(i + 1)] for i in range(d)]

    # Exact symmetric Gershgorin strict diagonal dominance check (computes j < i once!)
    diag_r = [0] * d
    off_sum = [0] * d
    for i in range(d):
        li = Li[i]
        ai = A_int[i]
        rii = Q2 * ai[i] - sum(map(mul, li, li))
        if rii <= 0:
            return False
        diag_r[i] = rii
        for j in range(i):
            rij = abs(Q2 * ai[j] - sum(map(mul, li[:j + 1], Li[j])))
            off_sum[i] += rij
            off_sum[j] += rij
    return all(diag_r[i] > off_sum[i] for i in range(d))


# ==============================================================================
# PART 1: EXACT INTEGER LOWER BOUND PROOF (g_d >= 0.635 = 127/200)
# ==============================================================================
def gen_ballot(n_sites, k_down):
    out = []
    def rec(pos, z, o, m):
        if pos == n_sites:
            if o == k_down:
                out.append(m)
            return
        if z < n_sites - k_down:
            rec(pos + 1, z + 1, o, m)
        if o < k_down and o + 1 <= z:
            rec(pos + 1, z, o + 1, m | (1 << pos))
    rec(0, 0, 0, 0)
    return out


def build_exact_sub_basis(k):
    res = []
    for S2 in range(0, k + 1, 2):
        kk = (k - S2) // 2
        mz = [m for m in range(1 << k) if m.bit_count() == kk]
        m2i = {m: i for i, m in enumerate(mz)}
        bals = gen_ballot(k, kk)
        if S2 == 0:
            dm = sum(1 << i for i in range(1, k, 2))
            j0 = bals.index(dm)
            bals[0], bals[j0] = bals[j0], bals[0]
        M = len(mz)
        cols = []
        for w in bals:
            st = []
            prs = []
            for pos in range(k):
                if ((w >> pos) & 1) == 0:
                    st.append(pos)
                else:
                    prs.append((st.pop(), pos))
            col = [0] * M
            for sub in range(1 << len(prs)):
                mask = 0
                sgn = 1
                for r in range(len(prs)):
                    if (sub >> r) & 1:
                        mask |= (1 << prs[r][0])
                        sgn = -sgn
                    else:
                        mask |= (1 << prs[r][1])
                col[m2i[mask]] += sgn
            cols.append(col)
        if S2 == 0:
            Dvec = cols[0]
            nrmD = sum(x * x for x in Dvec)
            orth = [Dvec]
            for j in range(1, len(cols)):
                c = sum(map(mul, Dvec, cols[j]))
                v = [nrmD * cols[j][r] - c * Dvec[r] for r in range(M)]
                g = 0
                for x in v:
                    g = math.gcd(g, abs(x))
                orth.append([x // g for x in v])
            cols = orth
        res.append((S2, mz, cols))
    return res


def build_and_check_Y_blocks(k, esb, Zp):
    """Build exact integer popcount-blocked operator Y_p (scaled by L_ALL = 2520)
    and independently verify exact SU(2) invariance: S_- Y_p == Y_{p+1} S_-."""
    p_masks = [[] for _ in range(k + 1)]
    m2p = [None] * (1 << k)
    for m in range(1 << k):
        p = m.bit_count()
        m2p[m] = (p, len(p_masks[p]))
        p_masks[p].append(m)
    Y_p = [[[0] * len(p_masks[p]) for _ in range(len(p_masks[p]))] for p in range(k + 1)]

    for mi, (S2, mz, cols) in enumerate(esb):
        Z = Zp[mi]
        d = len(cols)
        cur = [{mz[r]: cols[a][r] for r in range(len(mz)) if cols[a][r] != 0} for a in range(d)]
        for step in range(S2 + 1):
            p = (k - S2) // 2 + step
            wt = L_ALL // math.comb(S2, step)
            assert wt * math.comb(S2, step) == L_ALL
            mp = len(p_masks[p])
            Vd = [[0] * mp for _ in range(d)]
            for a in range(d):
                for m, v in cur[a].items():
                    Vd[a][m2p[m][1]] = v
            Vdt = [[Vd[a][i] for a in range(d)] for i in range(mp)]
            Tt = [[sum(map(mul, Vdt[i], Z[a])) for a in range(d)] for i in range(mp)]
            Yp = Y_p[p]
            for i in range(mp):
                ti = Tt[i]
                yi = Yp[i]
                for j in range(i, mp):
                    v = wt * sum(map(mul, ti, Vdt[j]))
                    if v != 0:
                        yi[j] += v
                        if i != j:
                            Yp[j][i] += v
            if step < S2:
                st1 = step + 1
                nxt = []
                for col in cur:
                    nc = {}
                    for mask, val in col.items():
                        for site in range(k):
                            if ((mask >> site) & 1) == 0:
                                m2 = mask | (1 << site)
                                nc[m2] = nc.get(m2, 0) + val
                    for val in nc.values():
                        assert val % st1 == 0
                    nxt.append({m: val // st1 for m, val in nc.items() if val != 0})
                cur = nxt

    # Independent exact check of SU(2) invariance: S_- Y_p == Y_{p+1} S_- on every popcount p!
    # Since Y is real symmetric and preserves S_z (popcount), [Y, S_-] = 0 implies [Y, S_+] = 0
    # and hence full SU(2) invariance!
    for p in range(k):
        mp, mp1 = len(p_masks[p]), len(p_masks[p + 1])
        Yp, Yp1 = Y_p[p], Y_p[p + 1]
        # Precompute S_- adjacency: for each i in p, list of j in p+1 obtained by flipping 1 zero bit to 1
        sm_fwd = []
        for m in p_masks[p]:
            sm_fwd.append([m2p[m | (1 << s)][1] for s in range(k) if ((m >> s) & 1) == 0])
        # Compute (S_- Y_p)[j][i] and (Y_{p+1} S_-)[j][i] for all (j in p+1, i in p)!
        # (S_- Y_p)[j][i] = sum_{r: j in sm_fwd[r]} Yp[r][i]
        # (Y_{p+1} S_-)[j][i] = sum_{q in sm_fwd[i]} Yp1[j][q]
        sm_rev = [[] for _ in range(mp1)]
        for r, lst in enumerate(sm_fwd):
            for j in lst:
                sm_rev[j].append(r)
        for j in range(mp1):
            rev_j = sm_rev[j]
            y1_j = Yp1[j]
            for i in range(mp):
                lhs = sum(Yp[r][i] for r in rev_j)
                rhs = sum(y1_j[q] for q in sm_fwd[i])
                assert lhs == rhs, f"SU(2) invariance check failed at k={k}, p={p}"
    return m2p, Y_p


def verify_lower_bound():
    t0 = time.time()
    # 1. Explicitly construct p4g on a 12x12 periodic Shastry-Sutherland torus and verify exact tiling!
    L = 12
    def modp(p): return (p[0] % L, p[1] % L)
    def comp(f, g):
        a, b, tx, c, d, ty = f
        A, B, TX, C, D, TY = g
        return (a * A + b * C, a * B + b * D, (a * TX + b * TY + tx) % L,
                c * A + d * C, c * B + d * D, (c * TX + d * TY + ty) % L)
    def apply_s(f, p):
        return ((f[0] * p[0] + f[1] * p[1] + f[2]) % L, (f[3] * p[0] + f[4] * p[1] + f[5]) % L)

    gens = [(1, 0, 2, 0, 1, 0), (1, 0, 0, 0, 1, 2), (0, -1, 1, 1, 0, 0), (0, 1, L - 1, 1, 0, 1)]
    G_set = {(1, 0, 0, 0, 1, 0)}
    q = [(1, 0, 0, 0, 1, 0)]
    while q:
        cur = q.pop()
        for g in gens:
            nxt = comp(g, cur)
            if nxt not in G_set:
                G_set.add(nxt)
                q.append(nxt)
    G = sorted(G_set)
    assert len(G) == 8 * (L // 2) * (L // 2)

    all_dimers = set()
    all_sq = set()
    for x in range(L):
        for y in range(L):
            all_sq.add(tuple(sorted([(x, y), modp((x + 1, y))])))
            all_sq.add(tuple(sorted([(x, y), modp((x, y + 1))])))
            if y % 2 == 1:
                if x % 2 == 0:
                    all_dimers.add(tuple(sorted([(x, y), modp((x + 1, y + 1))])))
                else:
                    all_dimers.add(tuple(sorted([(x, y), modp((x + 1, y - 1))])))
    assert len(all_dimers) == (L * L) // 2 and len(all_sq) == 2 * L * L
    for s in G:
        for u, v in all_dimers:
            assert tuple(sorted([apply_s(s, u), apply_s(s, v)])) in all_dimers
        for u, v in all_sq:
            assert tuple(sorted([apply_s(s, u), apply_s(s, v)])) in all_sq

    # 14-site 7d_T cluster C
    dmap = {}
    for a in range(-4, 5):
        for b in range(-4, 5):
            dmap[(a + b, a - b)] = ((2 * a, 2 * b + 1), (2 * a + 1, 2 * b + 2))
            dmap[(a + b, a - b + 1)] = ((2 * a + 1, 2 * b + 1), (2 * a + 2, 2 * b))
    dcoords = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 1)]
    C = []
    idxC = {}
    for dc in dcoords:
        u, v = dmap[dc]
        u, v = modp(u), modp(v)
        idxC[u] = len(C); C.append(u)
        idxC[v] = len(C); C.append(v)
    n = 14
    Cset = set(C)
    int_dimers = [(2 * i, 2 * i + 1) for i in range(7)]
    for u, v in int_dimers:
        assert tuple(sorted([C[u], C[v]])) in all_dimers
    int_sq = []
    for i in range(n):
        for j in range(i + 1, n):
            if tuple(sorted([C[i], C[j]])) in all_sq:
                int_sq.append((i, j))
    assert len(int_sq) == 16

    # Verify exact constant p4g tiling weights (every dimer gets 4, every sq bond gets 4*g!)
    w_dim = {e: Fraction(0) for e in all_dimers}
    w_sq = {e: Fraction(0) for e in all_sq}
    for s in G:
        for u, v in int_dimers:
            w_dim[tuple(sorted([apply_s(s, C[u]), apply_s(s, C[v])]))] += Fraction(1, 7)
        for u, v in int_sq:
            w_sq[tuple(sorted([apply_s(s, C[u]), apply_s(s, C[v])]))] += Fraction(4, 16)
    assert set(w_dim.values()) == {Fraction(4)} and set(w_sq.values()) == {Fraction(4)}

    # Verify nontrivial stabilizer involution perm in p4g
    perm = None
    for s in G:
        if {apply_s(s, p) for p in C} != Cset:
            continue
        p = [idxC[apply_s(s, x)] for x in C]
        if p != list(range(n)):
            perm = p
            break
    assert perm is not None and all(perm[perm[i]] == i for i in range(n))

    # 3 dimer-ordered overlap pairs and explicit verification of p4g equivalence s_r(subA) == subB!
    dim_pairs = [
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [2, 3, 8, 9, 12, 13, 4, 5, 10, 11]),
        ([2, 3, 6, 7, 8, 9, 10, 11, 12, 13], [12, 13, 6, 7, 9, 8, 10, 11, 2, 3]),
        ([0, 1, 2, 3, 6, 7, 8, 9], [3, 2, 8, 9, 0, 1, 7, 6]),
    ]
    for subA, subB in dim_pairs:
        assert any(all(apply_s(s, C[a]) == C[b] for a, b in zip(subA, subB)) for s in G)

    # 2. Decode exact integer dual certificate Z_int (17,798 ints) and build SU(2)-invariant Y_ops
    esb8 = build_exact_sub_basis(8)
    esb10 = build_exact_sub_basis(10)
    raw_low = zlib.decompress(base64.b85decode(LOW_PAYLOAD_B85))
    low_vals = struct.unpack(f"<{len(raw_low) // 4}i", raw_low)
    off = 0
    Z_int = []
    for subA, _ in dim_pairs:
        esb = esb8 if len(subA) == 8 else esb10
        Zp = []
        for _, _, cols in esb:
            d = len(cols)
            Z = [[0] * d for _ in range(d)]
            for a in range(d):
                for b in range(a, d):
                    v = low_vals[off]; off += 1
                    Z[a][b] = Z[b][a] = v
            Zp.append(Z)
        Z_int.append(Zp)
    assert off == len(low_vals)

    Y_ops = []
    for pi, (subA, _) in enumerate(dim_pairs):
        k = len(subA)
        Y_ops.append(build_and_check_Y_blocks(k, esb8 if k == 8 else esb10, Z_int[pi]))
    print(f"[lower] p4g tiling + SU(2)-invariant integer Y_ops verified in {time.time() - t0:.2f}s", file=sys.stderr)

    # Decode column index hints for Z2-even/odd Rumer bases
    raw_piv = zlib.decompress(base64.b85decode(PIV_PAYLOAD_B85))
    piv_vals = struct.unpack(f"<{len(raw_piv) // 2}H", raw_piv)
    piv_lists = {}
    poff = 0
    for S2 in range(0, n + 1, 2):
        ncp, ncm = piv_vals[poff], piv_vals[poff + 1]; poff += 2
        cp = list(piv_vals[poff:poff + ncp]); poff += ncp
        cm = list(piv_vals[poff:poff + ncm]); poff += ncm
        piv_lists[S2] = (cp, cm)
    assert poff == len(piv_vals)

    # Exact integer scaling for K_C(LOW_G)
    g_n, g_d = LOW_G.numerator, LOW_G.denominator
    S_H = math.lcm(28, 16 * g_d)
    S_Y = D_LOW * L_ALL
    S_K = math.lcm(S_H, S_Y)
    c_dim = S_K // 28
    c_sq = (S_K * g_n) // (16 * g_d)
    c_Y = S_K // S_Y

    # 3. Verify ALL 15 SU(2) x Z_2 irreps of (C^2)^14 in exact integer arithmetic!
    total_hilb_dim = 0
    for S2 in range(0, n + 1, 2):
        S = S2 // 2
        k = (n - S2) // 2
        d_expected = math.comb(n, k) - (math.comb(n, k - 1) if k > 0 else 0)
        total_hilb_dim += (S2 + 1) * d_expected

        mz = [m for m in range(1 << n) if m.bit_count() == k]
        M = len(mz)
        m2i = {m: i for i, m in enumerate(mz)}
        p_mz = [m2i[sum((1 << perm[i]) for i in range(n) if (m >> i) & 1)] for m in mz]

        bals = gen_ballot(n, k)
        assert len(bals) == d_expected
        if S2 == 0:
            dm = sum(1 << i for i in range(1, n, 2))
            j0 = bals.index(dm)
            bals[0], bals[j0] = bals[j0], bals[0]

        cp, cm = piv_lists[S2]
        assert len(cp) + len(cm) == d_expected
        if S2 == 0:
            assert cp[0] == 0

        # Build ONLY the selected even/odd Rumer columns (sparse!)
        needed = set(cp) | set(cm)
        ev_map = {}
        od_map = {}
        for idx_b in needed:
            w = bals[idx_b]
            st = []
            prs = []
            for pos in range(n):
                if ((w >> pos) & 1) == 0:
                    st.append(pos)
                else:
                    prs.append((st.pop(), pos))
            ep = {}
            op = {}
            for sub in range(1 << len(prs)):
                mask = 0
                sgn = 1
                for r in range(len(prs)):
                    if (sub >> r) & 1:
                        mask |= (1 << prs[r][0])
                        sgn = -sgn
                    else:
                        mask |= (1 << prs[r][1])
                i1 = m2i[mask]
                i2 = p_mz[i1]
                ep[i1] = ep.get(i1, 0) + sgn
                ep[i2] = ep.get(i2, 0) + sgn
                op[i1] = op.get(i1, 0) + sgn
                op[i2] = op.get(i2, 0) - sgn
            if idx_b in cp:
                ev_map[idx_b] = [(r, v) for r, v in ep.items() if v != 0]
            if idx_b in cm:
                od_map[idx_b] = [(r, v) for r, v in op.items() if v != 0]

        # Precompute sparse H_0 action on M_z = S basis states
        H_diag = [0] * M
        H_off = [[] for _ in range(M)]
        for r, m in enumerate(mz):
            dg = 0
            flips = {}
            for u, v in int_dimers:
                if ((m >> u) & 1) == ((m >> v) & 1):
                    dg += 4 * c_dim
                else:
                    dg += 2 * c_dim
                    r2 = m2i[m ^ (1 << u) ^ (1 << v)]
                    flips[r2] = flips.get(r2, 0) + 2 * c_dim
            for u, v in int_sq:
                if ((m >> u) & 1) == ((m >> v) & 1):
                    dg += c_sq
                else:
                    dg -= c_sq
                    r2 = m2i[m ^ (1 << u) ^ (1 << v)]
                    flips[r2] = flips.get(r2, 0) + 2 * c_sq
            H_diag[r] = dg
            H_off[r] = list(flips.items())

        # Precompute flat lookup tables for the 6 overlap channels (cache Yp[pidx2] rows!)
        chan_info = []
        for pi in range(3):
            m2p, Y_p = Y_ops[pi]
            for sgn, sub in [(+1, dim_pairs[pi][0]), (-1, dim_pairs[pi][1])]:
                sm = sum(1 << s for s in sub)
                r_to_loc = [None] * M
                groups_tmp = {}
                for r, m in enumerate(mz):
                    am = 0
                    for idx_i, s in enumerate(sub):
                        if (m >> s) & 1:
                            am |= (1 << idx_i)
                    p, pidx = m2p[am]
                    key = (p, m & (~sm))
                    if key not in groups_tmp:
                        groups_tmp[key] = []
                    groups_tmp[key].append((pidx, r))
                    r_to_loc[r] = (pidx, key)
                # Replace dict keys by compact integer IDs and pre-bind Y_p[p][pidx2] rows!
                key_to_id = {k_: idx_k for idx_k, k_ in enumerate(groups_tmp)}
                grp_rows = [None] * len(groups_tmp)
                for key, lst in groups_tmp.items():
                    Yp = Y_p[key[0]]
                    grp_rows[key_to_id[key]] = [(r2, Yp[pidx2]) for pidx2, r2 in lst]
                r_loc_id = [(pidx, key_to_id[key]) for pidx, key in r_to_loc]
                chan_info.append((sgn * c_Y, grp_rows, r_loc_id))

        for par_name, idxs, cmap in [("+", cp, ev_map), ("-", cm, od_map)]:
            d = len(idxs)
            if d == 0:
                continue
            tb = time.time()
            cols_sp = [cmap[c] for c in idxs]
            if S2 == 0 and par_name == "+":
                assert len(cols_sp[0]) == (1 << (n // 2)), "P|D_C> must equal +|D_C>!"
            M_mat = [[0] * d for _ in range(d)]
            for j in range(d):
                cj = cols_sp[j]
                v = [0] * M
                for r, val in cj:
                    v[r] += H_diag[r] * val
                    for r2, w in H_off[r]:
                        v[r2] += w * val
                for scY, grp_rows, r_loc_id in chan_info:
                    act = {}
                    for r, val in cj:
                        pidx, gid = r_loc_id[r]
                        if gid in act:
                            act[gid].append((pidx, val))
                        else:
                            act[gid] = [(pidx, val)]
                    for gid, items in act.items():
                        for r2, row in grp_rows[gid]:
                            s = 0
                            for pidx1, val1 in items:
                                s += row[pidx1] * val1
                            if s != 0:
                                v[r2] += scY * s
                for i in range(j + 1):
                    s = 0
                    for r, val in cols_sp[i]:
                        s += val * v[r]
                    M_mat[i][j] = M_mat[j][i] = s

            if S2 == 0 and par_name == "+":
                assert all(x == 0 for x in M_mat[0]), "Exact K_C^sym |D_C> == 0 failed!"
                M_chk = [row[1:] for row in M_mat[1:]]
            else:
                M_chk = M_mat
            st_exp = 7 if (S <= 2 and par_name == "-") else (6 if S <= 3 else 4)
            assert verify_pd_exact(M_chk, start_exp=st_exp), f"Exact PD failed on S={S}{par_name}"
            print(f"[lower] S={S}{par_name} (d={len(M_chk):3d}) EXACT INTEGER PASS ({time.time() - tb:.2f}s)", file=sys.stderr)

    assert total_hilb_dim == (1 << n)
    print(f"[lower] ALL 15 BLOCKS PROVED: g_d >= {LOW_G} in {time.time() - t0:.2f}s", file=sys.stderr)


# ==============================================================================
# PART 2: EXACT INTEGER + CERTIFIED-INTERVAL UPPER BOUND (g_d <= 0.69246)
# ==============================================================================
def mat_inv_frac(A):
    nn = len(A)
    M = [row[:] + [Fraction(1 if i == j else 0) for j in range(nn)] for i, row in enumerate(A)]
    for i in range(nn):
        piv = next(r for r in range(i, nn) if M[r][i] != 0)
        M[i], M[piv] = M[piv], M[i]
        inv = 1 / M[i][i]
        M[i] = [x * inv for x in M[i]]
        for r in range(nn):
            if r != i and M[r][i] != 0:
                f = M[r][i]
                M[r] = [M[r][c] - f * M[i][c] for c in range(2 * nn)]
    return [row[nn:] for row in M]


def mm_frac(A, B):
    r, k, c = len(A), len(B), len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(c)] for i in range(r)]


def mm_int(A, B):
    r, k, c = len(A), len(B), len(B[0])
    Bt = [[B[p][j] for p in range(k)] for j in range(c)]
    return [[sum(map(mul, A[i], Bt[j])) for j in range(c)] for i in range(r)]


def mmT_int(A, B):
    return [[sum(map(mul, A[i], B[j])) for j in range(len(B))] for i in range(len(A))]


def isqrt_iv(num, den):
    assert num >= 0 and den > 0
    big_n = num * S_IV * S_IV
    r = math.isqrt(big_n // den)
    assert r * r * den <= big_n < (r + 1) * (r + 1) * den
    return (r, r) if (r * r * den == big_n) else (r, r + 1)


def frac_iv(f):
    q, rem = divmod(f.numerator * S_IV, f.denominator)
    return (q, q) if rem == 0 else (q, q + 1)


def iv_mul(a, b):
    p1, p2, p3, p4 = a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]
    return min(p1, p2, p3, p4) // S_IV, (max(p1, p2, p3, p4) + S_IV - 1) // S_IV


def iv_add(a, b):
    return a[0] + b[0], a[1] + b[1]


def cg_iv(j1, m1, j2, m2, J, M):
    if m1 + m2 != M or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J or J < abs(j1 - j2) or J > j1 + j2:
        return (0, 0)
    kmin = max(0, j2 - J - m1, j1 - J + m2)
    kmax = min(j1 + j2 - J, j1 - m1, j2 + m2)
    fact = math.factorial
    s = Fraction(0)
    for k in range(kmin, kmax + 1):
        den = (fact(k) * fact(j1 + j2 - J - k) * fact(j1 - m1 - k) * fact(j2 + m2 - k)
               * fact(J - j2 + m1 + k) * fact(J - j1 - m2 + k))
        s += Fraction(-1 if (k & 1) else 1, den)
    if s == 0:
        return (0, 0)
    num = ((2 * J + 1) * fact(J + j1 - j2) * fact(J - j1 + j2) * fact(j1 + j2 - J)
           * fact(j1 + m1) * fact(j1 - m1) * fact(j2 + m2) * fact(j2 - m2) * fact(J + M) * fact(J - M))
    rad = Fraction(num, fact(j1 + j2 + J + 1)) * s * s
    lo, hi = isqrt_iv(rad.numerator, rad.denominator)
    return (lo, hi) if s > 0 else (-hi, -lo)


def Sz_dimer_frac(bit, s1, m1, s2, m2):
    if m1 != m2:
        return Fraction(0)
    if s1 == 1 and s2 == 1:
        return Fraction(m1, 2)
    if s1 != s2 and m1 == 0:
        return Fraction(1, 2) if bit == 0 else Fraction(-1, 2)
    return Fraction(0)


def mat_mul_exL(A_ex, B_lo, B_hi):
    r, k, c = len(A_ex), len(B_lo), len(B_lo[0])
    C_lo = [[0] * c for _ in range(r)]
    C_hi = [[0] * c for _ in range(r)]
    for i in range(r):
        ai = A_ex[i]
        clo, chi = C_lo[i], C_hi[i]
        for j in range(c):
            sl = 0
            sh = 0
            for p in range(k):
                a = ai[p]
                if a > 0:
                    sl += a * B_lo[p][j]
                    sh += a * B_hi[p][j]
                elif a < 0:
                    sl += a * B_hi[p][j]
                    sh += a * B_lo[p][j]
            clo[j] = sl // S_IV
            chi[j] = (sh + S_IV - 1) // S_IV
    return C_lo, C_hi


def mat_mulT_exR(A_lo, A_hi, B_ex):
    r, k, c = len(A_lo), len(A_lo[0]), len(B_ex)
    C_lo = [[0] * c for _ in range(r)]
    C_hi = [[0] * c for _ in range(r)]
    for i in range(r):
        alo, ahi = A_lo[i], A_hi[i]
        clo, chi = C_lo[i], C_hi[i]
        for j in range(c):
            bj = B_ex[j]
            sl = 0
            sh = 0
            for p in range(k):
                b = bj[p]
                if b > 0:
                    sl += alo[p] * b
                    sh += ahi[p] * b
                elif b < 0:
                    sl += ahi[p] * b
                    sh += alo[p] * b
            clo[j] = sl // S_IV
            chi[j] = (sh + S_IV - 1) // S_IV
    return C_lo, C_hi


def add_scaled_mat_iv(dst_lo, dst_hi, c_iv, A_lo, A_hi):
    cl, ch = c_iv
    for i in range(len(A_lo)):
        dl, dh, al, ah = dst_lo[i], dst_hi[i], A_lo[i], A_hi[i]
        for j in range(len(al)):
            p1, p2, p3, p4 = cl * al[j], cl * ah[j], ch * al[j], ch * ah[j]
            dl[j] += min(p1, p2, p3, p4) // S_IV
            dh[j] += (max(p1, p2, p3, p4) + S_IV - 1) // S_IV


def fiv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def fiv_mul(a, b):
    ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(ps), max(ps))


def fiv_sc(k, a):
    return (k * a[0], k * a[1]) if k >= 0 else (k * a[1], k * a[0])


def verify_upper_bound():
    t_start = time.time()
    H, R, perX, Nc = 4, 2, 4, 8
    mults = [10, 10, 4]
    jmax = 2
    blks = [(s, jL, jR) for s in (0, 1) for jL in range(jmax + 1) for jR in range(jmax + 1)
            if abs(jL - jR) <= s <= jL + jR]
    bidx = {b: i for i, b in enumerate(blks)}

    # 1. Decode exact integer M_int, rho_int (scale Q_UP = 10^14) and Cayley c_u_int (scale Q_U = 10^7)
    raw_up = zlib.decompress(base64.b85decode(UP_PAYLOAD_B85))
    up_vals = struct.unpack(f"<{len(raw_up) // 8}q", raw_up)
    off = 0
    M_int = []
    for _ in range(Nc):
        Mt = []
        for s, jL, jR in blks:
            nr, nc = mults[jR], mults[jL]
            mat = []
            for _r in range(nr):
                mat.append(list(up_vals[off:off + nc]))
                off += nc
            Mt.append(mat)
        M_int.append(Mt)
    rho_int = []
    for j in range(jmax + 1):
        mj = mults[j]
        mat = [[0] * mj for _ in range(mj)]
        for r in range(mj):
            for c in range(r, mj):
                mat[r][c] = mat[c][r] = up_vals[off]
                off += 1
        rho_int.append(mat)
    c_u_int = list(up_vals[off:off + 4])
    off += 4
    assert off == len(up_vals)

    # 2. Construct EXACT RATIONAL SU(2)-invariant orthogonal 4-site seam gate U_4 = (I-A)(I+A)^-1
    perms4 = [(1, 2, 0, 3), (1, 3, 2, 0), (0, 2, 3, 1), (1, 2, 3, 0)]
    G_basis = []
    for p in perms4:
        P = [[0] * 16 for _ in range(16)]
        for m in range(16):
            m2 = 0
            for k in range(4):
                if (m >> k) & 1:
                    m2 |= (1 << p[k])
            P[m2][m] = 1
        G_basis.append([[P[i][j] - P[j][i] for j in range(16)] for i in range(16)])

    A_ex = [[Fraction(sum(c_u_int[k] * G_basis[k][i][j] for k in range(4)), Q_U) for j in range(16)]
            for i in range(16)]
    IpA = [[Fraction(1 if i == j else 0) + A_ex[i][j] for j in range(16)] for i in range(16)]
    ImA = [[Fraction(1 if i == j else 0) - A_ex[i][j] for j in range(16)] for i in range(16)]
    U4_ex = mm_frac(ImA, mat_inv_frac(IpA))

    # Verify exact orthogonality U4^T U4 == I_16 and exact SU(2) invariance [U4, S_tot^z] == [U4, S_tot^x] == 0!
    for i in range(16):
        for j in range(16):
            assert sum(U4_ex[k][i] * U4_ex[k][j] for k in range(16)) == (1 if i == j else 0)
    Sz_tot = [sum((Fraction(1, 2) if ((m >> k) & 1) == 0 else Fraction(-1, 2)) for k in range(4)) for m in range(16)]
    Sx_tot = [[Fraction(0)] * 16 for _ in range(16)]
    for m in range(16):
        for k in range(4):
            Sx_tot[m ^ (1 << k)][m] += Fraction(1, 2)
    for i in range(16):
        for j in range(16):
            assert (Sz_tot[i] - Sz_tot[j]) * U4_ex[i][j] == 0
    USx = mm_frac(U4_ex, Sx_tot)
    SxU = mm_frac(Sx_tot, U4_ex)
    for i in range(16):
        for j in range(16):
            assert USx[i][j] == SxU[i][j]

    # Exact rational alpha, betaA, betaB contraction tables of U_4
    Sdot4 = [[[[Fraction(0)] * 16 for _ in range(16)] for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            for m in range(16):
                if ((m >> i) & 1) == ((m >> j) & 1):
                    Sdot4[i][j][m][m] += Fraction(1, 4)
                else:
                    Sdot4[i][j][m][m] -= Fraction(1, 4)
                    Sdot4[i][j][m ^ (1 << i) ^ (1 << j)][m] += Fraction(1, 2)
    E_ops = [
        [[Fraction(1, 16) if i == j else Fraction(0) for j in range(16)] for i in range(16)],
        [[Sdot4[0][1][i][j] / 3 for j in range(16)] for i in range(16)],
        [[Sdot4[2][3][i][j] / 3 for j in range(16)] for i in range(16)],
        [[Fraction(16, 9) * sum(Sdot4[0][1][i][k] * Sdot4[2][3][k][j] for k in range(16))
          for j in range(16)] for i in range(16)],
    ]
    U4T = [[U4_ex[j][i] for j in range(16)] for i in range(16)]
    alpha_ex = [[[None] * 4 for _ in range(4)] for _ in range(4)]
    for u in range(4):
        for v in range(u + 1, 4):
            UtO = mm_frac(mm_frac(U4T, Sdot4[u][v]), U4_ex)
            vals = [sum(E_ops[q][i][j] * UtO[j][i] for i in range(16) for j in range(16)) for q in range(4)]
            alpha_ex[u][v] = alpha_ex[v][u] = vals
    Sz4 = [[Fraction(1, 2) if ((m >> i) & 1) == 0 else Fraction(-1, 2) for m in range(16)] for i in range(4)]
    betaA_ex = [[[None, None] for _ in range(2)] for _ in range(4)]
    betaB_ex = [[[None, None] for _ in range(2)] for _ in range(4)]
    for u in range(4):
        UtSz = [[sum(U4_ex[k][i] * Sz4[u][k] * U4_ex[k][j] for k in range(16)) for j in range(16)] for i in range(16)]
        for p in range(2):
            betaA_ex[u][p][0] = sum(Sz4[p][i] * UtSz[i][i] * Fraction(1, 4) for i in range(16))
            betaB_ex[u][p][0] = sum(Sz4[2 + p][i] * UtSz[i][i] * Fraction(1, 4) for i in range(16))
            betaA_ex[u][p][1] = sum(Sz4[p][i] * Sdot4[2][3][i][j] * UtSz[j][i] * Fraction(4, 3)
                                    for i in range(16) for j in range(16))
            betaB_ex[u][p][1] = sum(Sz4[2 + p][i] * Sdot4[0][1][i][j] * UtSz[j][i] * Fraction(4, 3)
                                    for i in range(16) for j in range(16))

    # 3. Verify rho_0 > 0, Tr(rho_0) == 1, exact isometry defect eps_V, exact 8-site defect delta_fp!
    assert sum((2 * j + 1) * sum(rho_int[j][i][i] for i in range(mults[j])) for j in range(jmax + 1)) == Q_UP
    for j in range(jmax + 1):
        assert verify_pd_exact(rho_int[j], start_exp=6), f"rho_0 block j={j} failed PD check"

    Q2 = Q_UP * Q_UP
    max_frob2 = 0
    for t in range(Nc):
        for jL in range(jmax + 1):
            mj = mults[jL]
            G_m = [[0] * mj for _ in range(mj)]
            for bi, (s, jl, jr) in enumerate(blks):
                if jl != jL:
                    continue
                Mb = M_int[t][bi]
                nr = mults[jr]
                for i in range(mj):
                    for j in range(i, mj):
                        sval = sum(Mb[r][i] * Mb[r][j] for r in range(nr))
                        G_m[i][j] += sval
                        if i != j:
                            G_m[j][i] += sval
            f2 = sum((G_m[i][j] - (Q2 if i == j else 0)) ** 2 for i in range(mj) for j in range(mj))
            if f2 > max_frob2:
                max_frob2 = f2
    frob_ceil = math.isqrt(max_frob2)
    if frob_ceil * frob_ceil < max_frob2:
        frob_ceil += 1
    eps_V = Fraction(frob_ceil, Q2)
    assert eps_V < Fraction(1, 1000)

    def apply_E_site_int(t, r_cur):
        out = [[[0] * mults[j] for _ in range(mults[j])] for j in range(jmax + 1)]
        for bi, (s, jL, jR) in enumerate(blks):
            fac = (15 * (2 * jL + 1)) // (2 * jR + 1)
            P = mmT_int(mm_int(M_int[t][bi], r_cur[jL]), M_int[t][bi])
            dst = out[jR]
            mj = mults[jR]
            for i in range(mj):
                for j in range(mj):
                    dst[i][j] += fac * P[i][j]
        return out

    cur_r = rho_int
    for t in range(Nc):
        cur_r = apply_E_site_int(t, cur_r)
    scale_step = (15 * Q2) ** Nc
    scale_tot = Q_UP * scale_step
    delta_fp = Fraction(0)
    for j in range(jmax + 1):
        mj = mults[j]
        f2 = sum((cur_r[j][r][c] - rho_int[j][r][c] * scale_step) ** 2 for r in range(mj) for c in range(mj))
        val2 = (2 * j + 1) * (2 * j + 1) * mj * f2
        vc = math.isqrt(val2)
        if vc * vc < val2:
            vc += 1
        delta_fp += Fraction(vc, scale_tot)

    # 4. Certified 30-digit integer-interval evaluation of all 44 strip correlations
    k1_pairs = [(j1, j2) for j1 in range(jmax + 1)
                for j2 in range(max(0, j1 - 1), min(jmax, j1 + 1) + 1) if not (j1 == 0 and j2 == 0)]
    k1_idx = {p: i for i, p in enumerate(k1_pairs)}
    C_open_iv = [[], []]
    C_close_iv = [[], []]
    C_prop_iv = []
    for bit in (0, 1):
        for jL in range(jmax + 1):
            for s1 in (0, 1):
                for j1R in range(jmax + 1):
                    if (s1, jL, j1R) not in bidx:
                        continue
                    for s2 in (0, 1):
                        for j2R in range(jmax + 1):
                            if (s2, jL, j2R) not in bidx or (j1R, j2R) not in k1_idx:
                                continue
                            acc = (0, 0)
                            f_tot = iv_mul(isqrt_iv((2 * jL + 1) ** 2, (2 * j1R + 1) * (2 * j2R + 1)),
                                           frac_iv(Fraction(3, 2 * j1R + 1)))
                            for mL in range(-jL, jL + 1):
                                for ms in range(-min(s1, s2), min(s1, s2) + 1):
                                    szv = Sz_dimer_frac(bit, s1, ms, s2, ms)
                                    if szv == 0:
                                        continue
                                    mR = mL + ms
                                    if abs(mR) > min(j1R, j2R):
                                        continue
                                    t1 = iv_mul(frac_iv(szv), f_tot)
                                    t2 = iv_mul(cg_iv(jL, mL, s1, ms, j1R, mR), cg_iv(jL, mL, s2, ms, j2R, mR))
                                    acc = iv_add(acc, iv_mul(t1, iv_mul(t2, cg_iv(j2R, mR, 1, 0, j1R, mR))))
                            if acc != (0, 0):
                                C_open_iv[bit].append((jL, s1, j1R, s2, j2R, acc))
        for j1L, j2L in k1_pairs:
            for s1 in (0, 1):
                for s2 in (0, 1):
                    for jR in range(jmax + 1):
                        if (s1, j1L, jR) not in bidx or (s2, j2L, jR) not in bidx:
                            continue
                        acc = (0, 0)
                        f_pref = isqrt_iv((2 * j1L + 1) * (2 * j2L + 1), (2 * jR + 1) ** 2)
                        for mL in range(-min(j1L, j2L), min(j1L, j2L) + 1):
                            ein = cg_iv(j2L, mL, 1, 0, j1L, mL)
                            if ein == (0, 0):
                                continue
                            for ms in range(-min(s1, s2), min(s1, s2) + 1):
                                szv = Sz_dimer_frac(bit, s1, ms, s2, ms)
                                if szv == 0:
                                    continue
                                mR = mL + ms
                                if abs(mR) > jR:
                                    continue
                                t1 = iv_mul(iv_mul(frac_iv(szv), f_pref), ein)
                                t2 = iv_mul(cg_iv(j1L, mL, s1, ms, jR, mR), cg_iv(j2L, mL, s2, ms, jR, mR))
                                acc = iv_add(acc, iv_mul(t1, t2))
                        if acc != (0, 0):
                            C_close_iv[bit].append((j1L, j2L, s1, s2, jR, acc))
    for j1L, j2L in k1_pairs:
        for j1R, j2R in k1_pairs:
            for s in (0, 1):
                if (s, j1L, j1R) not in bidx or (s, j2L, j2R) not in bidx:
                    continue
                acc = (0, 0)
                f_tot = iv_mul(isqrt_iv((2 * j1L + 1) * (2 * j2L + 1), (2 * j1R + 1) * (2 * j2R + 1)),
                               frac_iv(Fraction(3, 2 * j1R + 1)))
                for mL in range(-min(j1L, j2L), min(j1L, j2L) + 1):
                    ein = cg_iv(j2L, mL, 1, 0, j1L, mL)
                    if ein == (0, 0):
                        continue
                    for ms in range(-s, s + 1):
                        mR = mL + ms
                        if abs(mR) > min(j1R, j2R):
                            continue
                        t1 = iv_mul(iv_mul(f_tot, ein), cg_iv(j2R, mR, 1, 0, j1R, mR))
                        t2 = iv_mul(cg_iv(j1L, mL, s, ms, j1R, mR), cg_iv(j2L, mL, s, ms, j2R, mR))
                        acc = iv_add(acc, iv_mul(t1, t2))
                if acc != (0, 0):
                    C_prop_iv.append((j1L, j2L, s, j1R, j2R, acc))

    # Build 4x4 unit cell bonds with disjoint 4-site full seam gates on {(4m,3),(4m+1,3),(4m,4),(4m+1,4)}
    pairs = []
    def add_pair(p1, p2):
        k1, k2 = p1[1] // H, p2[1] // H
        assert k1 == k2
        pos1, b1 = p1[0] * R + (p1[1] - k1 * H) // 2, (p1[1] - k1 * H) % 2
        pos2, b2 = p2[0] * R + (p2[1] - k2 * H) // 2, (p2[1] - k2 * H) % 2
        if pos1 > pos2 or (pos1 == pos2 and b1 > b2):
            pos1, b1, pos2, b2 = pos2, b2, pos1, b1
        sh = (pos1 // Nc) * Nc
        sp = (pos1 - sh, b1, pos2 - sh, b2)
        if sp in pairs:
            return pairs.index(sp)
        pairs.append(sp)
        return len(pairs) - 1

    base_gate = [(0, 3), (1, 3), (0, 4), (1, 4)]
    idx_c_top = add_pair(base_gate[0], base_gate[1])
    idx_c_bot = add_pair(base_gate[2], base_gate[3])
    s2g = {}
    for k in range(-1, 2):
        for m in range(-3, 5):
            for gi in range(4):
                pt = (base_gate[gi][0] + perX * m, base_gate[gi][1] + k * H)
                assert pt not in s2g
                s2g[pt] = (k, m, gi)
    bonds = []
    def compile_bond(s1, s2, is_sq):
        h1, h2 = s1 in s2g, s2 in s2g
        if not h1 and not h2:
            if s1[1] // H == s2[1] // H:
                bonds.append((0, is_sq, 0, 0, add_pair(s1, s2), -1))
        elif h1 and h2:
            k1, m1, u1 = s2g[s1]
            k2, m2, u2 = s2g[s2]
            assert k1 == k2 and m1 == m2
            bonds.append((1, is_sq, u1, u2, -1, -1))
        else:
            sg, sv = (s1, s2) if h1 else (s2, s1)
            k, m, u = s2g[sg]
            gs = [(base_gate[gi][0] + perX * m, base_gate[gi][1] + k * H) for gi in range(4)]
            if sv[1] // H == k:
                bonds.append((2, is_sq, u, -1, add_pair(gs[0], sv), add_pair(gs[1], sv)))
            else:
                assert sv[1] // H == k + 1
                bonds.append((3, is_sq, u, -1, add_pair(gs[2], sv), add_pair(gs[3], sv)))

    n_dim, n_sq = 0, 0
    for x in range(perX):
        for y in range(H):
            compile_bond((x, y), (x + 1, y), True); n_sq += 1
            compile_bond((x, y), (x, y + 1), True); n_sq += 1
            if y % 2 == 1:
                compile_bond((x, y), (x + 1, y + 1) if x % 2 == 0 else (x + 1, y - 1), False); n_dim += 1
    assert n_dim == 8 and n_sq == 32
    K_max = max(sp[2] + 1 for sp in pairs)

    M_sc = S_IV // Q_UP
    M_iv = [[[[x * M_sc for x in row] for row in M_int[t][bi]] for bi in range(len(blks))] for t in range(Nc)]
    rhos_lo = [[[[x * M_sc for x in row] for row in rho_int[j]] for j in range(jmax + 1)]]
    rhos_hi = [[[[x * M_sc for x in row] for row in rho_int[j]] for j in range(jmax + 1)]]
    for t in range(Nc - 1):
        out_lo = [[[0] * mults[j] for _ in range(mults[j])] for j in range(jmax + 1)]
        out_hi = [[[0] * mults[j] for _ in range(mults[j])] for j in range(jmax + 1)]
        for bi, (s, jL, jR) in enumerate(blks):
            fac_iv = frac_iv(Fraction(2 * jL + 1, 2 * jR + 1))
            T_lo, T_hi = mat_mul_exL(M_iv[t][bi], rhos_lo[t][jL], rhos_hi[t][jL])
            P_lo, P_hi = mat_mulT_exR(T_lo, T_hi, M_iv[t][bi])
            add_scaled_mat_iv(out_lo[jR], out_hi[jR], fac_iv, P_lo, P_hi)
        rhos_lo.append(out_lo)
        rhos_hi.append(out_hi)

    c_iv = []
    for pos1, b1, pos2, b2 in pairs:
        if pos1 == pos2:
            t = pos1
            lo_tot, hi_tot = 0, 0
            for bi, (s, jL, jR) in enumerate(blks):
                w_iv = frac_iv(Fraction(-3 if s == 0 else 1, 4) * (2 * jL + 1))
                T_lo, T_hi = mat_mul_exL(M_iv[t][bi], rhos_lo[t][jL], rhos_hi[t][jL])
                P_lo, P_hi = mat_mulT_exR(T_lo, T_hi, M_iv[t][bi])
                p_lo, p_hi = iv_mul(w_iv, (sum(P_lo[i][i] for i in range(mults[jR])),
                                           sum(P_hi[i][i] for i in range(mults[jR]))))
                lo_tot += p_lo
                hi_tot += p_hi
            c_iv.append((Fraction(lo_tot, S_IV), Fraction(hi_tot, S_IV)))
        else:
            length = pos2 - pos1
            t0, te = pos1 % Nc, pos2 % Nc
            X_lo = [[[0] * mults[j2] for _ in range(mults[j1])] for j1, j2 in k1_pairs]
            X_hi = [[[0] * mults[j2] for _ in range(mults[j1])] for j1, j2 in k1_pairs]
            for jL, s1, j1R, s2, j2R, civ in C_open_iv[b1]:
                T_lo, T_hi = mat_mul_exL(M_iv[t0][bidx[(s1, jL, j1R)]], rhos_lo[t0][jL], rhos_hi[t0][jL])
                P_lo, P_hi = mat_mulT_exR(T_lo, T_hi, M_iv[t0][bidx[(s2, jL, j2R)]])
                ki = k1_idx[(j1R, j2R)]
                add_scaled_mat_iv(X_lo[ki], X_hi[ki], civ, P_lo, P_hi)
            for st in range(1, length):
                ts = (pos1 + st) % Nc
                X2_lo = [[[0] * mults[j2] for _ in range(mults[j1])] for j1, j2 in k1_pairs]
                X2_hi = [[[0] * mults[j2] for _ in range(mults[j1])] for j1, j2 in k1_pairs]
                for j1L, j2L, s, j1R, j2R, civ in C_prop_iv:
                    kiL, kiR = k1_idx[(j1L, j2L)], k1_idx[(j1R, j2R)]
                    T_lo, T_hi = mat_mul_exL(M_iv[ts][bidx[(s, j1L, j1R)]], X_lo[kiL], X_hi[kiL])
                    P_lo, P_hi = mat_mulT_exR(T_lo, T_hi, M_iv[ts][bidx[(s, j2L, j2R)]])
                    add_scaled_mat_iv(X2_lo[kiR], X2_hi[kiR], civ, P_lo, P_hi)
                X_lo, X_hi = X2_lo, X2_hi
            lo_tot, hi_tot = 0, 0
            for j1L, j2L, s1, s2, jR, civ in C_close_iv[b2]:
                kiL = k1_idx[(j1L, j2L)]
                T_lo, T_hi = mat_mul_exL(M_iv[te][bidx[(s1, j1L, jR)]], X_lo[kiL], X_hi[kiL])
                P_lo, P_hi = mat_mulT_exR(T_lo, T_hi, M_iv[te][bidx[(s2, j2L, jR)]])
                p_lo, p_hi = iv_mul((3 * civ[0], 3 * civ[1]), (sum(P_lo[i][i] for i in range(mults[jR])),
                                                               sum(P_hi[i][i] for i in range(mults[jR]))))
                lo_tot += p_lo
                hi_tot += p_hi
            c_iv.append((Fraction(lo_tot, S_IV), Fraction(hi_tot, S_IV)))

    # 5. Exact CPTP telescoping + exact rational interval energy upper bound at HIGH_G = 0.69246!
    assert 3 * Nc * (1 + eps_V) ** (Nc - 1) <= 25
    assert 3 * K_max * (1 + eps_V) ** (K_max - 1) <= 37
    delta_tilde = delta_fp + 25 * eps_V
    L_seg = 1_000_000
    Delta_max = Fraction(3, 4) * ((L_seg - 2) * delta_tilde + 37 * eps_V)
    I_p = [(lo - Delta_max, hi + Delta_max) for lo, hi in c_iv]
    I_A, I_B = I_p[idx_c_top], I_p[idx_c_bot]

    ed_iv = (Fraction(0), Fraction(0))
    es_iv = (Fraction(0), Fraction(0))
    invN = Fraction(1, perX * H)
    for kind, is_sq, u, v, p0, p1 in bonds:
        if kind == 0:
            val = I_p[p0]
        elif kind == 1:
            a = alpha_ex[u][v]
            val = fiv_add(fiv_add((a[0], a[0]), fiv_sc(a[1], I_A)),
                          fiv_add(fiv_sc(a[2], I_B), fiv_sc(a[3], fiv_mul(I_A, I_B))))
        elif kind == 2:
            f0 = fiv_add((betaA_ex[u][0][0], betaA_ex[u][0][0]), fiv_sc(betaA_ex[u][0][1], I_B))
            f1 = fiv_add((betaA_ex[u][1][0], betaA_ex[u][1][0]), fiv_sc(betaA_ex[u][1][1], I_B))
            val = fiv_add(fiv_mul(I_p[p0], f0), fiv_mul(I_p[p1], f1))
        else:
            f0 = fiv_add((betaB_ex[u][0][0], betaB_ex[u][0][0]), fiv_sc(betaB_ex[u][0][1], I_A))
            f1 = fiv_add((betaB_ex[u][1][0], betaB_ex[u][1][0]), fiv_sc(betaB_ex[u][1][1], I_A))
            val = fiv_add(fiv_mul(I_p[p0], f0), fiv_mul(I_p[p1], f1))
        if is_sq:
            es_iv = fiv_add(es_iv, fiv_sc(invN, val))
        else:
            ed_iv = fiv_add(ed_iv, fiv_sc(invN, val))

    e_int_hi = ed_iv[1] + HIGH_G * es_iv[1]
    e_total_hi = Fraction(L_seg - 3, L_seg) * e_int_hi + Fraction(3, 16 * L_seg) * (2 + 8 * HIGH_G)
    margin = Fraction(-3, 8) - e_total_hi
    assert margin > 0, f"Upper bound failed: e_total_hi={float(e_total_hi):.9f}"
    print(f"[upper] PROVED: e_0({HIGH_G}) <= {float(e_total_hi):.9f} < -3/8 (margin={float(margin):.3e}, "
          f"eps_V<={float(eps_V):.2e}, delta_fp<={float(delta_fp):.2e}) in {time.time() - t_start:.2f}s", file=sys.stderr)


def enclosure():
    """Verify both rigorous bounds and return exact endpoints (lo, hi)."""
    verify_upper_bound()
    verify_lower_bound()
    return ("0.635", "0.69246")


if __name__ == "__main__":
    lo, hi = enclosure()
    print(json.dumps({"interval": [lo, hi]}))

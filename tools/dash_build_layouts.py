import json
def T(k,x,y,h,a="c",c=None):
    d={"k":k,"x":x,"y":y,"h":h,"a":a}
    if c: d["c"]=c
    return d
def L(k,x,y,h,a="c"): return T("="+k,x,y,h,a)
def tyres(xs,ys,h,pre="tyre"):
    return [T(f"{pre}_fl",xs[0],ys[0],h),T(f"{pre}_fr",xs[1],ys[0],h),T(f"{pre}_rl",xs[0],ys[1],h),T(f"{pre}_rr",xs[1],ys[1],h)]

def generic(H, accent="e8b030"):
    """MoTeC-style readout for screens the game draws entirely (no label art)."""
    g="8a8f98"; f=[]
    f.append({"bar":"rpm","rect":[10,8,502,8+round(H*0.08)]})
    top=8+round(H*0.08)+6
    f.append({"shift":[[10+i*41.0,top,10+i*41.0+37,top+round(H*0.035)] for i in range(12)],"mode":"light"})
    y0=top+round(H*0.06); rowh=(H-y0-round(H*0.2))/3
    cols=[(60,"SPEED","speed"),(60,"LAP","laps"),(60,"LAST","last")]
    for i,(x,lab,k) in enumerate(cols):
        yy=y0+rowh*i
        f.append(T("="+lab,14,yy+rowh*0.2,max(8,rowh*0.16),"l",c=g)); f.append(T(k,14,yy+rowh*0.62,min(rowh*0.4,30),"l"))
    for i,(lab,k) in enumerate([("DELTA","delta"),("FUEL","fuel"),("BEST","best")]):
        yy=y0+rowh*i
        f.append(T("="+lab,498,yy+rowh*0.2,max(8,rowh*0.16),"r",c=g)); f.append(T(k,498,yy+rowh*0.62,min(rowh*0.4,30),"r"))
    f.append(T("gear",256,y0+rowh*1.4,min(rowh*1.9,150),c="ffffff"))
    yb=H-round(H*0.1)
    for i,(lab,k) in enumerate([("TC","tc"),("ABS","abs"),("MAP","map"),("BIAS","bias"),("WATER","water"),("OIL","oil")]):
        x=43+i*85
        f.append(T("="+lab,x,yb-round(H*0.07),max(8,H*0.035),c=g)); f.append(T(k,x,yb+2,H*0.065))
    return f

DOC=("Per-car dash layouts. Key = the screen (labels) material in the car model; its texture is the "
 "background (tools/dash_bg.py extracts it to models/lmu/dash/<key>.png). Coordinates are texture pixels. "
 "Text fields: k = value key (gear rpm speed map tc abs plac pred delta last best cur laps stint water oil "
 "tyre_* tp_* (bar) tpk_* (kPa) bt_* (brake temps) fuel fuel_lap fuel_now fuel_used fuel_pct fuel_laps ve ve_n "
 "ve_now ve_last soc bias gap) or \"=TEXT\" for a fixed label; x/y = centre, h = digit height, a = l/c/r, "
 "c = hex colour. Other fields: {bar: rpm|soc|fuel|ve|thr|brk, rect:[x0,y0,x1,y1], dir: h|v, c} fills a bar; "
 "{dim: <same>, rect, dir} darkens the unfilled part of a bar printed in the art; {shift: [[x0,y0,x1,y1],...], "
 "mode: light|dim} shift lights; {when: pit, rect} only lit in the pit lane. screen = live area (the rest of "
 "the texture - banners, LED sprites - is drawn as unlit black). hide = overlay/data layers stacked on the "
 "screen that the game draws into at runtime; they are switched off.")
D={"_doc":DOC}

D["720EVO_HUD"]={"screen":[0,0,512,300],"hide":["720EVO_HUD_BG","720EVO_FLAGBG"],"fields":[
 T("map",158,50,15),T("tc",223,50,15),T("abs",288,50,15),T("plac",352,50,15),
 T("rpm",259,95,22),T("gear",259,163,94,c="ffffff"),T("speed",259,236,30),
 T("pred",91,104,22),T("delta",95,152,20),T("last",66,194,17),T("laps",154,194,17),
 T("water",58,253,17),T("oil",140,253,17),*tyres([376,438],[112,146],20),
 T("fuel",364,219,14),T("ve",450,219,14),T("ve_last",408,258,15)]}

D["992GT3-24_HUD"]={"screen":[0,0,512,192],"hide":["992GT3-24_HUDDATA"],"fields":[
 T("speed",255,15,14),T("gear",255,77,66,c="ffffff"),T("laps",380,15,11),T("plac",479,15,13),
 T("map",57,40,12),T("oil",166,41,12),T("water",166,66,12),T("ve_n",166,90,12),T("ve_last",166,114,12),
 T("tc",118,141,12),T("=4",182,141,12,c="f2f2f2"),T("abs",150,170,12),
 T("cur",384,61,20),T("delta",349,108,15),T("pred",419,108,13),
 *tyres([228,284],[146,172],12),T("bias",420,155,12),
 {"bar":"rpm","rect":[460,32,500,184],"dir":"v"}]}

lmp3=lambda data:{"screen":[0,0,512,282],"hide":[data],"fields":[
 T("last",110,38,20),T("best",415,38,20),T("gear",256,50,58,c="ffffff"),T("laps",256,113,16),
 T("fuel",140,89,16),T("delta",420,83,18),T("fuel_lap",140,132,16),T("speed",430,166,24),
 *tyres([215,296],[155,192],13,"tp"),T("oil",52,258,16),T("tc",138,258,22),T("water",461,258,16)]}
D["AD25_SWHEEL_HUD"]=lmp3("AD25_SWHEEL_DATA")
D["JSP325_SWHEEL_HUD"]=lmp3("JSP325_SWHEEL_DATA")
D["D09_SWHEEL_HUD"]=lmp3("D09_SWHEEL_DATA")

D["A424_SWHEEL_HUD"]={"screen":[0,0,512,320],"hide":["A424_SWHEEL_DATA"],"fields":[
 T("gear",258,98,68,c="ffffff"),T("gap",165,50,15),T("cur",150,82,17),T("best",150,115,17),T("laps",150,148,17),
 T("=+0.1",360,50,15,c="f2f2f2"),T("ve_now",360,82,16),T("ve_last",360,115,16),T("ve_n",360,148,16),
 *tyres([81,151],[177,201],11),T("speed",221,190,18),T("delta",290,190,15),
 T("bias",23,245,11),T("soc",352,245,14),T("=4",23,196,12,c="f2f2f2"),T("=3",487,196,12,c="f2f2f2"),
 T("=5",487,245,12,c="f2f2f2"),T("=2",340,298,22,c="f2f2f2")]}

D["VALK_SWHEEL_HUD"]={"screen":[0,0,512,310],"hide":["VALK_SWHEEL_DATA"],"fields":[
 T("gear",256,135,88,c="151515"),T("=3",32,31,14,c="f2f2f2"),T("=9",95,31,14,c="f2f2f2"),T("map",222,31,14),
 T("=2",286,31,14,c="f2f2f2"),T("bias",416,31,14),T("=5",480,31,14,c="f2f2f2"),
 *tyres([40,150],[64,95],12,"tp"),*tyres([362,472],[64,95],12),
 T("fuel",72,146,14),T("fuel_lap",150,141,14),T("fuel_now",150,166,14),
 T("delta",440,131,18),T("best",440,161,14),T("speed",256,282,26)]}

D["M4GT3_HUDBG"]={"screen":[0,0,512,320],"hide":["M4GT3_HUD_READOUT"],"fields":[
 {"bar":"rpm","rect":[6,10,291,32]},T("speed",82,89,40),T("gear",262,118,104,c="ffffff"),
 T("map",378,50,18),T("tc",430,50,18),T("abs",482,50,18),
 T("delta",438,108,22),T("last",438,168,20),T("best",438,229,20),
 T("fuel_lap",60,186,16),T("fuel",60,240,16),T("water",29,295,14),T("oil",81,295,14),
 T("=27",212,295,14,c="f2f2f2"),T("bt_fl",305,295,14),T("stint",373,295,14),T("laps",428,295,14),T("ve_n",481,295,14)]}

D["BMWM_SWHEEL_HUD"]={"screen":[0,0,512,316],"hide":["BMW_MH_HUDDATA"],"fields":[
 T("map",27,37,15),T("=4",80,37,15,c="f2f2f2"),T("stint",133,37,15),T("=1",186,37,15,c="f2f2f2"),
 T("fuel_lap",334,37,14),T("tc",391,37,15),T("=6",437,37,15,c="f2f2f2"),T("=4",485,37,15,c="f2f2f2"),
 T("speed",80,120,34),T("gear",256,118,104,c="ffffff"),T("delta",430,120,24),
 T("=2",197,235,22,c="f2f2f2"),T("bias",314,235,22),T("last",440,216,13),T("best",440,249,13),
 T("soc",36,300,14),T("ve_last",104,300,14),T("water",178,290,13),T("oil",340,290,13)]}

D["BMW_SWHEEL_HUDB"]={"screen":[0,0,512,312],"hide":["BMW_MH_SWHEELDATAB"],"fields":[
 T("bias",30,40,12),T("=7",76,40,13,c="f2f2f2"),T("tc",122,40,13),T("=4",390,40,13,c="f2f2f2"),
 T("=3",436,40,13,c="f2f2f2"),T("=5",483,40,13,c="f2f2f2"),T("laps",180,45,20),T("fuel_laps",330,45,20),
 T("gear",256,125,96,c="ffffff"),T("speed",74,125,38),T("delta",437,102,24),
 T("best",435,207,14),T("last",435,245,14),T("soc",37,295,15),T("oil",106,295,15),T("rpm",255,281,13)]}

D["CADV_SHWEEL_HUD"]={"screen":[0,0,512,302],"hide":["CADV_SHWEEL_HUD_DATA","CADV_FLAGDISPLAY"],"fields":[
 T("last",45,72,13),T("fuel",129,72,16),T("best",45,115,13),T("stint",129,115,16),T("speed",87,162,28),
 T("gear",256,95,112,c="ffffff"),T("laps",368,72,16),T("delta",453,72,18),T("cur",425,112,18),
 T("soc",455,163,18),T("bias",110,222,18),*tyres([214,297],[212,270],16),
 T("tc",440,222,13),T("=4",485,222,13,c="f2f2f2"),T("=R",30,282,16,c="f2f2f2"),T("=3",87,282,16,c="f2f2f2"),
 T("=5",368,282,16,c="f2f2f2"),T("=2",453,282,16,c="f2f2f2")]}

D["C8GT3_SWHEEL_HUD"]={"screen":[0,0,512,346],"hide":["C8GT3_SWHEEL_DATA"],"fields":[
 T("gear",70,75,104,c="ffffff"),T("speed",465,42,15),T("fuel_lap",465,88,13),T("ve_last",465,134,13),
 T("cur",351,30,24),T("delta",351,82,22),T("last",211,128,18),T("best",351,128,18),
 T("water",43,168,13),T("oil",112,168,13),T("laps",211,168,15),T("fuel",351,168,15),
 T("tc",25,214,12),T("=3",72,214,12,c="f2f2f2"),T("abs",120,214,12),T("=2",25,258,12,c="f2f2f2"),T("map",120,258,12),
 T("ve_n",190,214,12),T("fuel_pct",279,214,12),T("fuel",190,258,12),T("fuel_lap",279,258,12),
 {"when":"pit","rect":[0,282,128,312]},
 {"shift":[[i*64+4,316,i*64+60,343] for i in range(8)],"mode":"light"}]}

D["F296_HUD"]={"screen":[0,0,512,300],"hide":["F296_HUD_DATA"],"fields":[
 T("speed",52,75,22),{"shift":[[170+i*12.6,69,179+i*12.6,80] for i in range(13)],"mode":"light"},
 T("gear",255,150,48,c="ffffff"),T("bias",381,34,13),T("laps",432,34,14),
 T("abs",128,228,14),T("=3",371,232,14,c="f2f2f2"),T("=2",421,232,14,c="f2f2f2"),T("tc",471,232,14),
 T("water",254,228,14),T("oil",314,228,14),T("last",80,285,17),T("delta",254,278,20),T("pred",428,285,17)]}

D["F296_HUD_EVO"]={"screen":[0,0,512,300],"hide":["F296_HUD_DATA"],"fields":[
 T("speed",64,68,18),T("bias",369,38,13),T("gear",255,150,46,c="ffffff"),
 T("ve_last",196,228,13),T("ve_now",252,228,13),T("stint",309,228,13),
 T("=3",371,232,14,c="f2f2f2"),T("=2",421,232,14,c="f2f2f2"),T("tc",471,232,14),T("abs",132,238,16),
 T("last",80,285,17),T("delta",256,285,18),T("pred",428,285,17)]}

D["F499_SWHEELHUD"]={"screen":[0,0,512,304],"hide":["F499_SWHEELHUDBKG"],"fields":[
 T("rpm",58,45,17),T("ve_n",157,45,17),T("ve_last",246,45,17),T("fuel_lap",342,45,17),T("fuel_pct",444,45,17),
 {"bar":"soc","rect":[19,64,493,76],"c":"3c8cff"},
 T("cur",58,150,13),T("pred",153,150,13),T("soc",250,150,17),T("bias",345,150,17),T("=3.0",443,150,17,c="f2f2f2"),
 *tyres([60,112],[200,228],14),T("gear",253,213,56,c="ffffff"),*tyres([395,447],[200,228],14,"bt"),
 T("=4",46,285,16,c="f2f2f2"),T("=3",380,285,16,c="f2f2f2"),T("=1.2",464,285,16,c="f2f2f2")]}

D["F499_SWHEELHUD24"]={"screen":[0,0,512,312],"hide":["F499_SWHEELHUDBKG"],"fields":[
 T("gear",256,140,88,c="ffffff"),T("ve_n",392,40,20),T("=5",34,120,20,c="f2f2f2"),T("ve_last",392,120,20),
 T("=3",476,120,20,c="f2f2f2"),T("laps",256,220,18),T("delta",87,175,26),T("pred",425,175,22),
 T("soc",42,272,18),T("fuel_pct",121,272,18),T("bias",207,272,18),T("=2",299,272,18,c="f2f2f2"),
 T("=4",381,272,18,c="f2f2f2"),T("tc",460,272,18)]}

D["MUSTANG_HUDBG"]={"screen":[0,0,512,306],"hide":["MUSTANG_HUDDATA"],"fields":[
 T("fuel_lap",16,40,13,"l"),T("=+0.2",16,79,13,"l",c="f2f2f2"),T("fuel_now",16,119,13,"l"),T("fuel_used",16,157,13,"l"),
 T("last",494,40,14,"r"),T("delta",494,79,14,"r"),T("pred",494,119,14,"r"),T("ve_n",494,157,14,"r"),
 T("gear",270,86,68,c="ffffff"),T("bias",230,157,13,"l"),
 *tyres([55,125],[210,238],12,"bt"),*tyres([220,292],[210,238],12,"tp"),*tyres([385,455],[210,238],12),
 T("map",39,287,18),T("tc",163,287,18),T("=4",225,287,18,c="f2f2f2"),T("=3",287,287,18,c="f2f2f2"),
 T("abs",349,287,18),T("laps",472,287,18)]}

D["GMR001_SWHEEL_HUD"]={"screen":[0,0,512,292],"hide":["GMR001_SWHEEL_DATA"],"fields":[
 T("tc",30,16,12),T("map",87,16,12),T("=5",144,16,12,c="f2f2f2"),T("speed",256,14,18),T("cur",425,16,15),
 T("ve_n",50,74,16),T("fuel",131,74,16),T("delta",50,116,16),T("=RACE",131,116,12,c="f2f2f2"),
 T("gear",256,112,96,c="ffffff"),T("stint",375,78,16),T("soc",459,78,16),T("last",425,122,20),
 T("bias",34,172,14),T("=3",34,224,14,c="f2f2f2"),T("=4",34,274,14,c="f2f2f2"),
 T("=3",92,170,15,c="f2f2f2"),T("=4",146,170,15,c="f2f2f2"),T("tc",92,220,15),T("=2",146,220,15,c="f2f2f2"),
 T("=6",92,270,15,c="f2f2f2"),T("=2",146,270,15,c="f2f2f2"),*tyres([216,296],[214,262],16)]}

D["ISO6_SWHEEL_BG"]={"screen":[0,0,512,316],"hide":["IS06_SWHEELDATA"],"fields":[
 {"bar":"fuel","rect":[6,165,18,308],"dir":"v","c":"e0b030"},{"bar":"soc","rect":[494,165,506,308],"dir":"v","c":"3c8cff"},
 {"bar":"thr","rect":[494,8,506,152],"dir":"v","c":"50d070"},
 *tyres([68,148],[94,130],13,"bt"),T("gear",255,104,78,c="ffffff"),
 T("cur",482,75,13,"r"),T("delta",482,106,15,"r"),T("pred",482,134,13,"r"),
 T("laps",224,166,12),T("plac",285,166,12),T("speed",314,203,18,"r"),T("bias",314,241,16,"r"),
 *tyres([68,148],[194,236],13),*tyres([362,442],[194,236],13,"tp"),T("map",182,275,13,"r"),T("=3",427,275,13,"r",c="f2f2f2")]}

D["HRK_HUDBG"]={"screen":[0,0,512,430],"hide":["HRK_HUDDATA"],"fields":[
 T("=4",30,52,26,c="f2f2f2"),T("=2",159,52,26,c="f2f2f2"),T("abs",223,52,26),T("=1",480,52,26,c="f2f2f2"),
 T("cur",90,132,26),T("delta",422,132,26),T("speed",255,113,24,c="141414"),T("gear",255,250,136,c="ffffff"),
 T("bias",38,395,18),T("rpm",269,395,24),T("oil",377,395,24),T("water",466,395,24)]}

D["SC63_SWHEEL_HUD"]={"screen":[0,0,512,304],"hide":["SC93_HUD_DATA"],"fields":[
 T("bias",43,38,18),T("tc",128,38,18),T("pred",256,38,22),T("=5",383,38,18,c="f2f2f2"),T("=3",468,38,18,c="f2f2f2"),
 T("=4",43,92,18,c="f2f2f2"),T("=1",128,92,18,c="f2f2f2"),T("=3",43,148,18,c="f2f2f2"),T("=5",128,148,18,c="f2f2f2"),
 T("water",205,100,18),T("gear",268,94,52,c="ffffff"),
 {"dim":"ve","rect":[173,166,391,190]},T("=3",352,160,15,c="f2f2f2"),T("soc",430,160,15),
 T("ve_n",182,220,17,"l"),T("ve_last",303,220,17),T("ve_now",452,220,17),
 {"dim":"fuel","rect":[173,236,471,255]},T("stint",332,284,17),T("delta",424,284,17),
 *tyres([64,134],[226,281],16)]}

D["LEXUSRCF_HUDBG"]={"screen":[0,0,512,286],"hide":["LEXUSRCF_HUD_DATA"],"fields":[
 {"bar":"rpm","rect":[0,4,512,46]},T("speed",82,112,40),T("cur",340,82,17,"r"),T("pred",340,120,17,"r"),
 T("fuel",478,80,17,"r"),T("bias",474,118,17,"r"),
 T("tpk_fl",78,162,15,"r"),T("tpk_rl",78,194,15,"r"),T("tyre_fl",172,162,15,"r"),T("tyre_rl",172,194,15,"r"),
 T("tyre_fr",372,152,15,"r"),T("tyre_rr",372,182,15,"r"),T("tpk_fr",470,152,15,"r"),T("tpk_rr",470,182,15,"r"),
 T("gear",256,180,66,c="ffffff"),T("=3",331,225,14,c="f2f2f2"),T("tc",370,225,14),T("abs",408,225,14),
 T("=4",445,225,14,c="f2f2f2"),T("=2",485,225,14,c="f2f2f2"),T("ve_n",172,263,17,"r"),T("plac",23,262,14)]}

D["AMGGT3_HUDBG"]={"screen":[0,0,512,390],"hide":["AMGGT3_HUDDATA"],"fields":[
 {"bar":"rpm","rect":[12,68,422,76]},T("ve_n",472,66,15),T("speed",255,122,34),
 T("abs",362,135,24),T("tc",420,135,24),T("map",479,135,24),T("gear",255,222,78,c="ffffff"),
 T("fuel_used",419,203,24),T("cur",419,260,22),T("best",419,314,22),T("plac",100,305,30),
 T("delta",218,314,15),T("laps",484,370,18)]}

oreca=lambda:{"screen":[0,0,512,320],"hide":["ORECA07_SWHEELHUDBKG"],"fields":[
 T("last",102,32,26),T("gap",450,30,22),T("gear",255,55,78,c="ffffff"),
 T("water",60,100,18),T("fuel",146,100,18),T("fuel_lap",357,100,18),T("speed",444,100,22),
 T("bias",121,158,18),T("=3",43,175,22,c="f2f2f2"),T("tc",470,175,22),
 *tyres([213,298],[163,238],22),T("stint",123,285,22),T("map",390,285,22)]}
D["ORECA07_SWHEELHUD"]=oreca()

p9=[T("laps",49,22,16),T("stint",93,22,16),T("fuel",204,17,12,"r"),T("fuel_lap",204,38,12,"r"),
 T("gear",270,64,88,c="ffffff"),*tyres([371,445],[38,112],18),{"bar":"soc","rect":[33,57,77,145],"dir":"v","c":"3c8cff"},
 T("=34",99,112,12,c="f2f2f2"),T("speed",164,74,18),T("delta",164,118,18),T("ve_last",40,176,13),
 T("tc",473,220,14),T("last",447,270,18)]
D["P9X8_SWHEELHUD"]={"screen":[0,0,512,320],"hide":["P9X8_SWHEELHUDBKG"],"fields":p9+[
 T("rpm",270,145,15),T("=5",35,296,13,c="f2f2f2"),T("bias",92,296,13),T("=2",189,296,13,c="f2f2f2")]}
D["P9X8_SWHEELHUD25"]={"screen":[0,0,512,318],"hide":["P9X8_SWHEELHUDBKG"],"fields":p9+[
 T("rpm",270,139,13),T("=5",35,306,13,c="f2f2f2"),T("bias",92,306,13),T("=2",189,306,13,c="f2f2f2")]}

D["911_HUDBG"]={"screen":[0,0,512,322],"hide":["911_HUDBKG"],"fields":[
 T("=2",84,24,17,"r",c="f2f2f2"),T("tc",172,24,17,"r"),T("speed",255,24,26),T("=5",412,24,17,"r",c="f2f2f2"),
 T("=4",500,24,17,"r",c="f2f2f2"),T("oil",172,69,16,"r"),T("water",172,104,16,"r"),T("last",90,160,22),
 T("gear",255,118,98,c="ffffff"),T("delta",420,92,22),T("pred",420,155,22),
 T("fuel",175,206,16,"r"),T("fuel_lap",175,239,16,"r"),T("fuel_used",175,268,16,"r"),
 *tyres([220,292],[235,268],15,"tp"),T("bias",505,213,16,"r"),T("laps",505,239,16,"r"),T("stint",505,268,16,"r"),
 T("cur",255,306,18)]}

D["P963_SWHUD_BKG"]={"screen":[0,124,512,432],"hide":["P963_HUDBG"],"fields":[
 T("=R",39,157,15,c="f2f2f2"),T("oil",85,157,15),T("=3",129,157,15,c="f2f2f2"),T("stint",173,157,15),
 T("=2",338,157,15,c="f2f2f2"),T("=4",382,157,15,c="f2f2f2"),T("water",427,157,15),T("=26",472,157,15,c="f2f2f2"),
 {"bar":"fuel","rect":[11,196,36,391],"dir":"v","c":"e0b030"},{"bar":"ve","rect":[476,196,501,391],"dir":"v","c":"3c8cff"},
 T("bias",88,208,18),T("tc",166,208,18),T("soc",88,258,18),T("=4",166,258,18,c="f2f2f2"),
 T("gear",256,225,88,c="ffffff"),T("cur",394,236,26),
 T("fuel_lap",79,318,16),T("fuel",156,318,16),T("ve_last",79,372,16),T("ve_n",156,372,16),
 *tyres([228,284],[320,360],16),T("pred",394,318,22),T("last",394,372,22)]}

D["SCG007_SWHEELBKG"]={"screen":[0,0,512,326],"hide":["SCG007_SWHEELDATA"],"fields":[
 T("speed",334,55,30,"r"),T("laps",420,55,26,"r"),T("ve_n",87,130,26),T("gear",255,172,118,c="ffffff"),
 T("last",424,130,26),T("pred",424,215,26),T("ve_last",87,215,26),T("tc",187,290,30),
 T("=2",256,290,30,c="f2f2f2"),T("=5",323,290,30,c="f2f2f2")]}

D["GR10_SWHEELHUD"]={"screen":[0,0,512,292],"hide":["GR10_SWHEELHUDBKG"],"fields":[
 T("stint",166,18,18,"r"),T("fuel",166,48,16,"r"),T("fuel_lap",166,74,16,"r"),T("fuel_now",166,100,16,"r"),
 T("=3",166,130,16,"r",c="f2f2f2"),T("=58",166,160,16,"r",c="f2f2f2"),T("oil",166,184,16,"r"),T("water",166,210,16,"r"),
 T("speed",255,55,40),T("gear",256,160,96,c="ffffff"),T("cur",425,18,18),T("soc",482,50,18,"r"),
 T("bias",504,83,18,"r"),T("tc",504,110,11,"r"),T("=4",504,124,11,"r",c="f2f2f2"),T("=3",504,138,11,"r",c="f2f2f2"),
 T("delta",425,184,24),T("laps",86,239,18),T("last",256,239,18),T("pred",425,239,18),
 T("ve_n",95,273,14),T("ve_last",158,273,14),T("=3",350,273,15,c="f2f2f2"),T("=4",420,273,15,c="f2f2f2")]}

D["VW680_SWHEEL_HUD"]={"screen":[0,0,512,292],"hide":["VW680_SWHEEL_HUDBKG"],"fields":[
 T("ve_n",115,34,13,c="101010"),T("ve_last",212,34,13,c="101010"),T("delta",297,34,13,c="101010"),
 T("last",397,34,13,c="101010"),
 T("tp_fl",157,60,14,"r"),T("tyre_fl",157,89,14,"r",c="f2f2f2"),T("bt_fl",157,117,14,"r"),
 T("tp_rl",157,190,14,"r"),T("tyre_rl",157,218,14,"r",c="f2f2f2"),T("bt_rl",157,247,14,"r"),
 T("tp_fr",356,60,14,"l"),T("tyre_fr",356,89,14,"l",c="f2f2f2"),T("bt_fr",356,117,14,"l"),
 T("tp_rr",356,190,14,"l"),T("tyre_rr",356,218,14,"l",c="f2f2f2"),T("bt_rr",356,247,14,"l"),
 T("gear",254,88,62,c="ffffff"),T("speed",212,153,22,c="101010"),T("rpm",297,160,13),T("cur",254,196,22,c="101010"),
 T("bias",208,248,13,c="101010")]}

D["AMR_V_GT3EVO_HUBBG"]={"screen":[0,0,512,290],"hide":["AMR_V_GT3EVO_HUD_DATA"],"fields":[
 T("gear",256,105,70,c="141414"),T("ve_n",12,108,17,"l"),T("fuel_lap",155,108,17,"r"),T("last",500,108,17,"r"),
 T("speed",12,168,22,"l"),T("laps",155,168,19,"r"),T("bias",358,168,17,"l"),T("delta",500,168,19,"r"),
 T("water",78,199,11,"l"),T("oil",150,199,11,"l"),
 *[T(v,x,244,16,c=None if not v.startswith("=") else "f2f2f2") for v,x in
   [("=4",32),("=2",96),("=3",160),("=1",224),("=2",288),("=4",352),("abs",416),("tc",480)]]]}

D["GINETTA_SWHEEL_DATA"]={"screen":[0,0,512,286],"fields":generic(286)}
D["C8R_HUDBKG"]={"screen":[0,0,512,312],"fields":generic(312)}
D["F488GTE_DISPLAYBG"]={"screen":[0,0,512,366],"fields":generic(366)}
json.dump(D,open('repo/tools/dash_layouts.json','w'),indent=1)
print(len(D)-1,"layouts")

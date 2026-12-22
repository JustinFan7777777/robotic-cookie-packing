/** Generate talk figures directly from the scored runs and first wrist JPEGs. */
const fs = require("node:fs");
const {join, dirname} = require("node:path");
const assert = require("node:assert/strict");
const {createCanvas, loadImage} = require("@napi-rs/canvas");
const out = process.argv[2];
const preview = process.argv.includes("--case-preview");
const data = JSON.parse(fs.readFileSync(join(out,preview ? "progress" : "analysis","comparison.json")));
const canvas = createCanvas(1920,1080), c = canvas.getContext("2d");
const navy="#0a151f", card="#152836", dark="#0d202f", muted="#afc5d2", white="#eff7fa";
const green="#75e5c1", gold="#ffd08a", blue="#93bdfb", coral="#ffad91";
const colors=[gold,blue,green];
const names={rule16:"RGB rule 16 px",rule20:"RGB rule 20 px",always:"Always Retry Twice",foreground:"Foreground RGB",skydive:"Live Skydive"};
function rect(x,y,w,h,color,r=0){
  c.fillStyle=color;c.beginPath();c.roundRect(x,y,w,h,r);c.fill();
}
function txt(s,x,y,size,color=white,bold=500,align="left",max=1776,mono=false){
  c.fillStyle=color;c.textAlign=align;c.font=bold+" "+size+"px "+(mono?"Menlo":"Arial");
  assert(c.measureText(s).width<=max,s+" exceeds "+max);c.fillText(s,x,y);
}
function tag(s,x,y,color=muted,align="left",max=1750){
  txt(s,x,y,23,color,600,align,max,true);
}
function header(i,section,title,subtitle){
  rect(0,0,1920,1080,navy);
  tag("A3    /    LIVE VISUAL GRASP RECOVERY",72,69,green);
  tag(i+"    /    "+section,1848,69,muted,"right");
  txt(title,72,158,64,white,700);
  txt(subtitle,72,215,32,muted);
}
function footer(a,b){
  rect(72,885,1776,2,"#355063");
  txt(a,72,952,35,white,600);
  txt(b,72,1014,29,muted);
}
function write(file){
  fs.writeFileSync(join(out,preview?"progress":".",file+".png"),canvas.toBuffer("image/png"));
}
function get(panel,level,method){
  const list=data.summary.filter(r=>r.panel===panel&&r.level===level&&r.method===method);
  assert.equal(list.length,1);return list[0];
}
async function mechanism(){
  const runs=["clean","mild","severe"].map(level=>data.runs.find(r=>r.new&&r.seed===20106&&r.method==="skydive"&&r.level===level));
  assert(runs.every(r=>r.first_step===135&&r.first_column==="D"));
  assert.deepEqual(runs.map(r=>r.score),[10,9,10]);
  assert.deepEqual(runs.map(r=>r.first_choice),["carry","carry","return"]);
  assert.deepEqual(runs.map(r=>r.returns),[0,0,2]);
  assert.equal(runs[1].fault_location,"uncredited");
  assert.equal(runs[2].fault_location,"source");
  assert.equal(runs[2].first_delivered,0);
  header("01","SEED 20106    /    STEP 135","Skydive catches the large tilt and misses the smaller one",
    "Same layout, same five cookies, three live trials. These wrist crops show what changed at the first lift.");
  for(const [i,r] of runs.entries()){
    const x=72+600*i, mid=x+288;
    rect(x,260,576,582,card,20);
    txt(["Normal","Mild tilt","Severe tilt"][i],x+28,317,35,colors[i],700);
    tag(r.first_tilt.toFixed(1)+"°",x+546,315,muted,"right");
    const im=await loadImage(join(dirname(out),r.run,"decision-"+String(r.attempts[0].ticket).padStart(2,"0")+"-wrist.jpg"));
    assert.equal(im.width,256);assert.equal(im.height,256);
    c.save();c.beginPath();c.roundRect(x+28,350,520,310,10);c.clip();
    c.drawImage(im,64,84,128,76,x+28,350,520,310);c.restore();
    txt(r.returns?"Return twice, change column":"Carry to target",mid,721,35,white,700,"center",540);
    txt(r.score+" / 10     ·     "+r.returns+" returns     ·     "+r.steps+" steps",mid,793,29,r.success?green:coral,600,"center",535);
  }
  footer("The mild grasp leaves one cookie uncredited. The severe case succeeds using other groups.",
    "Angles are simulator measurements for analysis. Skydive saw the camera views and page controls.");
  write("mechanism");
}
async function diagnostic(){
  function trial(seed,m){
    return data.runs.find(r=>r.seed===seed&&r.method===m&&r.level==="severe"&&(m==="rule16"||r.new));
  }
  const rule=trial(20106,"rule16"),filtered=trial(20106,"foreground"),later=trial(20104,"foreground");
  const live=trial(20104,"skydive");
  assert.equal(rule.first_state,filtered.first_state);
  assert.equal(later.attempts[2].state,live.attempts[2].state);
  assert.deepEqual(rule.attempts[0].raw_rows,[90,90,90,90,90]);
  assert.deepEqual(filtered.attempts[0].foreground_rows,[110,110,110,176,110]);
  assert.deepEqual(later.attempts[2].foreground_rows,[109,96,114,90,110]);
  assert.equal(live.attempts[2].choice,"carry");
  assert.equal(later.steps-live.steps,357);
  assert(later.success&&live.success);
  header("04","DIAGNOSTIC    /    RGB STRIPS","What the detectors see in five narrow strips",
    "Markers show the median detected row in each strip. A cross marks a strip without a detected edge.");
  const examples=[
    [rule,0,"Original RGB","raw_rows","Five hits on the tabletop","Both thresholds carry. The arm scores 9/10."],
    [filtered,0,"Foreground RGB","foreground_rows","One strip has no hit","The rule returns the load. It scores 10/10."],
    [later,2,"Foreground RGB","foreground_rows","New grasp, 19 px deviation","The rule returns again. Skydive carries."]
  ];
  for(const [i,[r,j,name,field,why,outcome]] of examples.entries()){
    const a=r.attempts[j], x=72+600*i, mid=x+288;
    rect(x,260,576,590,card,20);
    txt(name,x+24,316,35,colors[i],700);
    tag(r.seed+" / "+a.step,x+550,313,muted,"right",190);
    const im=await loadImage(join(dirname(out),r.run,"decision-"+String(a.ticket).padStart(2,"0")+"-wrist.jpg"));
    // Use a uniform 4x crop. Mark x at strip centers and y at the median, never at a simulated pose.
    c.drawImage(im,62,81,132,86,x+24,347,528,344);
    for(const [k,edge] of a[field].entries()){
      const cx=x+24+([107,117,128,138,148][k]-62+0.5)*4;
      const miss=edge===176, cy=347+((miss?153:edge)-81+0.5)*4;
      for(const [width,color] of [[9,navy],[4,miss?coral:colors[i]]]){
        c.beginPath();c.strokeStyle=color;c.lineWidth=width;
        if(miss){c.moveTo(cx-9,cy-9);c.lineTo(cx+9,cy+9);c.moveTo(cx-9,cy+9);c.lineTo(cx+9,cy-9);}
        else{c.moveTo(cx-9,cy);c.lineTo(cx+9,cy);}
        c.stroke();
      }
    }
    txt(why,mid,755,32,white,700,"center",542);
    txt(outcome,mid,806,26,muted,500,"center",548);
  }
  footer("On the replacement grasp in 20104, Skydive saves two returns and 357 steps. Both score 10/10.",
    "The left and middle runs share a first-lift state. The right panel shows a later check in a separate trial. Labels give seed and step.");
  write("detectors");
}
function value(r,k){
  return k==="mean_steps"?r[k].toFixed(1):r[k]+" / "+r.n;
}
function chart(panel,cols,starts,labels){
  const primary=panel==="matched";
  labels.forEach(([s,x],i)=>tag(s,x,298,i===0?green:blue,"center"));
  for(const [i,[title]] of cols.entries())txt(title,starts[i],353,28,muted,600,"center",i===cols.length-1?330:216);
  txt("Method",98,353,28,muted,600);
  for(const [j,[key,name]] of Object.entries(names).entries()){
    const y=380+94*j;
    const live=key==="skydive";
    rect(72,y,1776,85,live?"#153c3d":j%2?dark:card,12);
    txt(name,98,y+55,34,live?green:white,700,"left",388);
    for(const [i,[,level,k]] of cols.entries()){
      const r=get(panel,level,key),v=value(r,k);
      if(primary)assert.equal(r.n,4);
      txt(v,starts[i],y+55,34,live?green:k==="successes"?white:muted,600,"center",175,true);
    }
  }
}
function matched(){
  const normal=get("matched","clean","skydive"),blind=get("matched","clean","always");
  const saved=(100*(1-normal.mean_steps/blind.mean_steps)).toFixed(1);
  assert.equal(normal.first_returns,0);assert.equal(normal.successes,4);
  assert(get("matched","mild","always").successes>get("matched","mild","skydive").successes);
  header("02","MATCHED STUDY    /    FOUR SEEDS","Selective returns save motion on normal grasps",
    "Each column uses the same four D-start layouts. Mild errors are one third of the severe pose changes.");
  const cols=[["Normal","clean","successes"],["Mild","mild","successes"],["Severe","severe","successes"],
    ["Normal","clean","first_returns"],["Mild","mild","first_returns"],["Severe","severe","first_returns"],["Mean steps","clean","mean_steps"]];
  chart("matched",cols,[548,717,883,1100,1265,1430,1705],[["TASK SUCCESS",717],["FIRST LIFT RETURNS",1265],["NORMAL",1705]]);
  footer("Skydive uses "+saved+"% fewer normal-grasp steps than fixed retries. Fixed retries win on mild errors.",
    "Success requires 10 stable placements. A first return is a request to put the grasp back. Each fraction covers four trials.");
  write("results");
}
function historical(){
  const severe=m=>get("previous","severe",m);
  assert.equal(severe("skydive").successes,8);assert.equal(severe("skydive").contained,7);
  assert.equal(severe("rule20").scored,7);
  header("03","ORIGINAL STUDY    /    EIGHT SEVERE SEEDS","Stronger controls also recover severe grasps",
    "Original live trials and two fixed thresholds, with two new comparators on the same eight severe cases.");
  chart("previous",[["Success","severe","successes"],["Contained","severe","contained"],
    ["First return","severe","first_returns"],["Mean steps","severe","mean_steps"],["Success","severe_all_scored","successes"]],
    [606,867,1127,1380,1700],[["SEVERE CASES",993],["ALL SCORED",1700]]);
  footer("Skydive fills all eight targets. On 20101, one cookie ends outside both trays.",
    "Contained requires success, the expected source count and zero spills. All scored excludes 20120 for every method.");
  write("historical");
}
(async()=>{await mechanism();await diagnostic();if(!preview){matched();historical();}})().catch(e=>{console.error(e);process.exitCode=1;});

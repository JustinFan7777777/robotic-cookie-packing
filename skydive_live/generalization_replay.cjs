/** Three independently executed rollouts aligned on control step, with held inspections. */
const fs=require("node:fs"),{join}=require("node:path");
const assert=require("node:assert/strict"),{once}=require("node:events"),{spawn}=require("node:child_process");
const {createCanvas,loadImage}=require("@napi-rs/canvas");
const [dir,...ids]=process.argv.slice(2);
const W=1600,H=900,fps=16;
const canvas=createCanvas(W,H),ctx=canvas.getContext("2d");
const bg="#0a151f",card="#152836",line="#35505f",white="#ecf5fa",muted="#b8cbd7";
const accent=["#f6ce89","#92befd","#78e5c1"],red="#ffb38e";
const labels=["Rule   /   16 px","Rule   /   20 px","Skydive"];
const profiles={clean:"Undisturbed control",reverse:"Reverse tilt",slide:"Sideways slip",reference:"Reference tilt",offset:"Off-center tilt"};
const defects={
  clean:"The gripper lifts five cookies without any artificial disturbance.",
  reverse:"The middle cookie turns −40° and shifts 22 mm along X and 6 mm upward.",
  slide:"The middle cookie moves 22 mm along negative X and 5 mm downward, without added rotation.",
  reference:"The middle cookie turns 50° and shifts 18 mm along negative X.",
  offset:"The second cookie turns 40° and shifts 16 mm along negative X and 6 mm downward."
};
const phases={
  observe:"Scanning trays",approach:"Approaching",pre_close:"Aligning",descend:"Descending",
  close:"Grasping",lift:"Lifting",check_lift:"Inspecting",move_to_slot:"Transferring",
  lower:"Lowering",open:"Releasing",retract:"Retracting",check_release:"Checking tray",
  return_high:"Returning",return_low:"Putting back",open_source:"Releasing",clear_source:"Clearing tray",
  full:"Checking score",hold:"Holding",retreat_source:"Backing off"
};
function text(s,x,y,size,color=white,weight=600,align="left",font="Arial",width=1510){
  ctx.textAlign=align;ctx.fillStyle=color;ctx.font=weight+" "+size+"px "+font;
  assert(ctx.measureText(String(s)).width<=width,s);ctx.fillText(String(s),x,y);
}
function mono(s,x,y,color=muted,align="left",size=18,width=1510){
  text(s,x,y,size,color,600,align,"Menlo",width);
}
function box(x,y,w,h,c,r=0){
  ctx.fillStyle=c;ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fill();
}
function panel(id){
  const path=join(dir,"..",id);
  const read=s=>fs.readFileSync(join(path,s),"utf8").trim();
  const r=JSON.parse(read("general-audit.json"));
  assert.equal(r.run,id);
  const trace=read("trace.jsonl").split("\n").map(JSON.parse);
  const frames=trace.filter(f=>["frame","result"].includes(f.kind));
  const shots=read("stream.jsonl").split("\n").map(JSON.parse);
  if(r.status==="stopped" && shots.length===frames.length-1){
    const last=frames.at(-1);
    assert.equal(last.ticket,15);
    const jpg=key=>fs.readFileSync(join(path,"decision-15-"+key+".jpg")).toString("base64");
    shots.push({elapsed:last.elapsed,step:last.step,front:jpg("front"),detail:jpg("source")});
  }
  assert.equal(frames.length,shots.length);
  for(const [i,f] of frames.entries()){
    assert.equal(f.elapsed,shots[i].elapsed); assert.equal(f.step??f.steps,shots[i].step);
    Object.assign(f,shots[i]);
  }
  const lifts=frames.filter(f=>f.gate==="lift");
  for(const [j,a] of r.attempts.entries()){
    assert.equal(a.ticket,lifts[j].ticket);
    assert.equal(a.step,lifts[j].step);
    assert.equal(a.choice,trace.find(t=>t.kind==="accepted"&&t.ticket===a.ticket).choice);
  }
  return {r,frames,lifts,plans:trace.filter(t=>t.kind==="plan")};
}
const es=ids.map(panel),runs=es.map(e=>e.r),live=runs[2];
assert.deepEqual(runs.map(r=>r.method),["rule16","rule20","skydive"]);
const {seed,profile}=live;
assert(runs.every(r=>r.seed===seed&&r.profile===profile&&r.condition!=="diagnostic"));
const target=join(dir,"comparisons");fs.mkdirSync(target,{recursive:true});
const base=join(target,String(seed));
const end=Math.max(...runs.map(r=>r.steps));
const events=new Map();
function add(t,duration,title,caption,save=false){
  events.set(t,{duration,title,caption,save});
}
add(0,1.55,profiles[profile]+"   /   First grasp",defects[profile]);
const times=[...new Set(runs.flatMap(r=>r.attempts.map(a=>a.step)))].sort((x,y)=>x-y);
for(const t of times){
  const lifts=runs.map(r=>r.attempts.find(a=>a.step===t));
  const active=lifts.filter(Boolean);
  const common=active.length>=2 && active.every(a=>a.state_sha256===active[0].state_sha256);
  const different=common && new Set(active.map(a=>a.choice)).size>1;
  const first=t===times[0];
  let title=first?"The first inspection":(active[0].column+"   /   Inspect the next grasp");
  let caption="Each wrist view shows the current load. A return sends the arm back to the source tray.";
  if(different)title="Same grasp, different decisions";
  if(common&&lifts[0]&&lifts[1]&&lifts[0].edge_delta_px===lifts[1].edge_delta_px){
    const a=lifts[1];
    if(a.rgb_edges.every(y=>y===90)){
      caption="All five scan strips stop at row 90. Both rules measure a 0 px difference and request Carry.";
    }else if(lifts[0].choice!==lifts[1].choice){
      caption="The measured difference is "+a.edge_delta_px+" px. The 16 px rule asks for a return. The 20 px rule accepts the load.";
    }else{
      caption="The rules measure a "+a.edge_delta_px+" px difference. Both request "+(a.choice==="return"?"Return.":"Carry.");
    }
  }else if(lifts[2]){
    const a=lifts[2];
    caption=a.choice==="return"?"Skydive requests another return after inspecting the new grasp.":
      "Skydive accepts the grasp in column "+a.column+". The controller checks contact before moving.";
  }
  if(active.length===3&&common&&!different)title=active[0].choice==="carry"?"All three approve this grasp":"All three request a return";
  add(t,different?3.8:first?3.1:1.35,title,caption,first||different);
}
for(const [j,p] of es[2].plans.entries()){
  if(!j||events.has(p.step)||!live.attempts.some(a=>a.attempt===j&&a.choice==="return"))continue;
  const retry=es[2].plans[j-1].column===p.column;
  add(p.step,1.2,retry?"Skydive retries column "+p.column:"Skydive switches to column "+p.column,
    retry?"After release, the operator selects the same column and waits for a fresh wrist image.":
    "The recovery instructions allow another source column after two returns.");
}
const passed=runs.filter(r=>r.success).length;
const title=passed===3?"All three fill the target":passed===0?"All three miss the target":
  live.success&&passed===1?"Only Skydive fills the target":!live.success&&passed===2?"Both rules fill the target":"Compare the final outcomes";
const verdict=runs.some(r=>r.status==="stopped")?"The rule reached its decision limit. Its original run ended without a benchmark score.":
  "Outside both trays at the end      16 px   "+runs[0].outside+"       /       20 px   "+runs[1].outside+"       /       Skydive   "+live.outside;
add(end,3.9,title,verdict,true);

async function feed(f,a,i,x,y,w){
  const img=await loadImage(Buffer.from(a?f.detail:f.front,"base64"));
  const n=a?128:256,off=(256-n)/2;
  ctx.save();ctx.beginPath();ctx.roundRect(x,y,w,w,10);ctx.clip();
  ctx.drawImage(img,off,off,n,n,x,y,w,w);
  // The rule markers are post-run measurements from the original 256 px image.
  if(i<2&&a){
    const k=w/128;
    for(const [j,pos] of [107,117,128,138,148].entries()){
      const dx=x+k*(pos-64+.5),dy=y+k*(a.rgb_edges[j]-64+.5);
      box(dx-9,dy-3.5,18,7,bg,3);box(dx-8,dy-2,16,4,accent[i],2);
    }
  }
  ctx.restore();
}
async function draw(t,cue){
  box(0,0,W,H,bg);
  mono("A3   /   GRASP RECOVERY     +     "+profiles[profile].toUpperCase(),44,45,accent[2]);
  mono("SEED "+seed+"    /    STEP "+String(t).padStart(4,"0"),1556,45,muted,"right");
  const header=cue?.title??(t<times[0]?"The arm prepares the first grasp":"Following each decision through to placement");
  text(header,43,106,46,white,700);
  for(const [i,e] of es.entries()){
    const x=44+i*510,mid=x+246,c=accent[i],done=t>=e.r.steps;
    const a=cue&&e.r.attempts.find(a=>a.step===t);
    const f=a?e.lifts.find(f=>f.step===t):e.frames.findLast(f=>f.step<=t);
    const plan=e.plans.findLast(p=>p.step<=t);
    box(x,139,492,580,card,16);
    text(labels[i],x+22,184,32,c,700);
    mono("STEP "+f.step,x+468,182,muted,"right",17);
    await feed(f,a,i,x+34,201,424);
    const action=done&&e.r.status==="stopped"?"Decision limit":done?e.r.score+" / 10    ·    "+(e.r.success?"Success":"Failed"):
      a?(a.choice==="return"?"Return to source":"Carry to target"):
      plan&&plan.step===t?"Select column "+plan.column:(phases[f.phase]||"In motion")+(f.column?"   ·   "+f.column:"");
    text(action,mid,668,30,done&&!e.r.success?red:c,700,"center","Arial",466);
    const note=done&&e.r.status==="stopped"?"NO FINAL SCORE":done?e.r.steps+" STEPS   /   "+e.r.outside+" OUTSIDE":
      a?(i<2?"EDGE GAP  "+a.edge_delta_px+" PX    /    "+a.column:"LEFT WRIST   /   "+a.column):"FRONT CAMERA";
    mono(note,mid,701,muted,"center",17,470);
  }
  box(44,742,1512,4,line,2);if(t>0)box(44,742,1512*t/end,4,accent[2],2);
  const subtitle=t<times[0]?defects[profile]:t>=Math.min(...runs.map(r=>r.steps))?
    "Completed runs hold their final frame. The score counts stable cookies in the target.":
    "The same V1 controller executes all three runs. The operator can veto a transfer or select another column.";
  text(cue?.caption??subtitle,44,799,27,white,500);
  text("Recorded MuJoCo cameras    /    Synced by step    /    Edited holds    /    Wrist views at 2× with rule markers added in replay",44,856,22,muted,400);
}
async function render(){
  const out=base+".mp4";
  assert(!fs.existsSync(out),"Use a new destination");
  const ff=spawn("ffmpeg",["-v","error","-n","-f","rawvideo","-pix_fmt","rgba","-s",W+"x"+H,
    "-r",String(fps),"-i","pipe:0","-an","-c:v","libx264","-crf","17","-threads","2",
    "-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",out],{stdio:["pipe","ignore","inherit"]});
  const done=once(ff,"close");
  const points=new Set(events.keys());
  for(let t=0;t<end;t+=4)points.add(t);
  for(const t of [...points].sort((a,b)=>a-b)){
    const cue=events.get(t);
    await draw(t,cue);
    if(cue?.save)fs.writeFileSync(base+"-step-"+t+".png",canvas.toBuffer("image/png"));
    const frame=canvas.data();
    for(let k=0;k<(cue?Math.round(cue.duration*fps):1);k++)
      if(!ff.stdin.write(frame))await once(ff.stdin,"drain");
  }
  ff.stdin.end();assert.equal((await done)[0],0);
  console.log(seed,runs.map(r=>r.score),out);
}
render().catch(e=>{console.error(e);process.exitCode=1});

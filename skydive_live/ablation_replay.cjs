/** Camera-only replay of three recorded episodes, synchronized on controller steps. */
const fs=require("node:fs");
const {join,dirname}=require("node:path");
const {spawn}=require("node:child_process");
const {once}=require("node:events");
const assert=require("node:assert/strict");
const {createCanvas,loadImage}=require("@napi-rs/canvas");
const [dir,key,...ids]=process.argv.slice(2);
assert.equal(ids.length,3);
const fresh=key.startsWith("strength-");
const fixed=key.startsWith("rules-");
const root=dirname(dir), dest=join(dir,"comparisons");
fs.mkdirSync(dest,{recursive:true});
const target=join(dest,key+".mp4");
assert(!fs.existsSync(target),"Use a fresh name.");
const names=fresh?["Normal","Mild","Severe"]:fixed?["RGB rule 16 px","RGB rule 20 px","Skydive"]:["Always Retry Twice","Foreground RGB","Skydive"];
const colors=["#ffd08a","#93bdfb","#75e5c1"],bg="#0a151f",white="#edf5fb",grey="#b5c9d5",red="#ffaf89";
const W=1600,H=900,fps=16,canvas=createCanvas(W,H),g=canvas.getContext("2d");
const namesOf={offset:"Off-center tilt",reverse:"Reverse tilt",slide:"Sideways slip",reference:"Reference tilt",clean:"Normal grasp"};
const phases={observe:"Selecting a group",approach:"Approaching",pre_close:"Aligning",descend:"Descending",close:"Grasping",lift:"Lifting",check_lift:"Inspecting",move_to_slot:"Carrying",lower:"Lowering",open:"Placing",retract:"Retracting",check_release:"Checking tray",return_high:"Returning",return_low:"Putting back",open_source:"Releasing",clear_source:"Clearing tray",full:"Checking score",hold:"Holding",retreat_source:"Backing off"};
function rect(x,y,w,h,fill,r=0){
  g.fillStyle=fill;g.beginPath();g.roundRect(x,y,w,h,r);g.fill();
}
function text(s,x,y,size,color=white,weight=600,align="left",limit=1512,font="Arial"){
  g.fillStyle=color;g.textAlign=align;g.font=weight+" "+size+"px "+font;
  assert(g.measureText(s).width<=limit,s);g.fillText(s,x,y);
}
function mono(s,x,y,size=18,color=grey,align="left",limit=1512){
  text(s,x,y,size,color,600,align,limit,"Menlo");
}
function read(id){
  const path=join(root,id);
  const load=n=>fs.readFileSync(join(path,n+".jsonl"),"utf8").trim().split("\n").map(JSON.parse);
  const trace=load("trace"),stream=load("stream"),first=trace[0];
  const frames=trace.filter(x=>["frame","result"].includes(x.kind));
  // The historical stop flushed the decision JPEGs before the final stream entry.
  if(first.protocol==="gen20-rule"&&first.seed===20120&&trace.at(-1).kind==="stop"&&frames.length===stream.length+1){
    const last=frames.at(-1);
    assert.equal(last.ticket,15);assert.equal(last.gate,"pick");
    const front=fs.readFileSync(join(path,"decision-15-front.jpg")).toString("base64");
    assert.equal(require("node:crypto").createHash("sha256").update(front).digest("hex"),last.images.front);
    stream.push({step:last.step,elapsed:last.elapsed,front});
  }
  assert.equal(frames.length,stream.length);
  const byStep=new Map(),gates=new Map(),responses=trace.filter(e=>e.kind==="accepted");
  const meta=trace.find(e=>e.kind==="terminal_audit");
  for(const [i,f] of frames.entries()){
    const k=f.step??f.steps;
    assert.equal(stream[i].step,k);assert.equal(stream[i].elapsed,f.elapsed);
    const shot={...stream[i],phase:f.phase,column:f.column};
    byStep.set(k,shot);
    if(f.gate==="lift"){
      const action=responses.find(e=>e.ticket===f.ticket);
      if(!action)continue;
      assert.equal(action.step,k);
      gates.set(k,{...shot,choice:action.choice});
    }
  }
  const end=stream.at(-1).step;
  assert(meta||trace.some(e=>e.kind==="limit")||(first.protocol==="gen20-rule"&&first.seed===20120&&trace.at(-1).kind==="stop"));
  return {first,byStep,gates,end,score:frames.at(-1).score,outside:meta?.metrics.cookies_outside_containers,
          returns:responses.filter(e=>e.choice==="return").length,position:0};
}
const runs=ids.map(read),seed=runs[0].first.seed;
assert(runs.every(e=>e.first.seed===seed));
if(fresh){
  assert(runs.every(e=>e.first.protocol==="abl-skydive"));
  assert.equal(runs[0].first.profile,"clean");
  assert.equal(runs[1].first.profile,"mild_"+runs[2].first.profile);
}else{
  assert(runs.every(e=>e.first.profile===runs[0].first.profile));
  if(fixed){
    assert(["gen16-rule","abl-rule16"].includes(runs[0].first.protocol));
    assert(["gen20-rule","abl-rule20"].includes(runs[1].first.protocol));
  }else{
    assert.equal(runs[0].first.protocol,"abl-always");
    assert.equal(runs[1].first.protocol,"abl-foreground");
  }
  assert.equal(runs[2].first.operator,"Skydive");
}
const profile=runs[2].first.profile;
const title=(profile.startsWith("mild_")?"Mild · ":"")+namesOf[profile.replace("mild_","")];
const end=Math.max(...runs.map(e=>e.end)),times=[...new Set(runs.flatMap(e=>[...e.gates.keys()]))].sort((a,b)=>a-b);
const first=times[0];
const events=new Set([0,...times,end]);
for(let k=0;k<end;k+=4)events.add(k);
const order=[...events].sort((a,b)=>a-b);
const explanation=fresh?"The initial layout is fixed. Only the first grasp changes. Each panel shows a separate live Skydive trial.":
  "All methods use the same V1 motion controller. Each operator decides whether to carry the lifted batch.";
async function draw(step){
  rect(0,0,W,H,bg);
  mono("A3   /   "+(fresh?"SKYDIVE AT THREE SEVERITIES":"INTERVENTION POLICIES")+"   /   "+title.toUpperCase(),44,46,21,colors[2]);
  mono("SEED "+seed+"    /    STEP "+String(step).padStart(4,"0"),1556,46,20,grey,"right");
  const heading=step===end?"Final task outcomes":step===first?"Inspect the first grasp":times.includes(step)?"A new wrist observation":
    step<first?"The arm lifts a group of five":"Follow each decision through to placement";
  text(heading,44,110,46,white,700);
  for(const [i,r] of runs.entries()){
    const x=44+510*i,c=colors[i],mid=x+246;
    const a=r.gates.get(step),done=step>=r.end;
    let t=Math.min(step,r.end);
    while(!r.byStep.has(t)&&t>0)t--;
    const f=a||r.byStep.get(t);
    rect(x,142,492,574,"#152836",18);
    text(names[i],x+22,187,32,c,700,"left",358);
    mono("STEP "+f.step,x+470,185,16,grey,"right");
    const img=await loadImage(Buffer.from(a?f.detail:f.front,"base64"));
    g.save();g.beginPath();g.roundRect(x+34,202,424,424,12);g.clip();
    const offset=a?64:0;
    g.drawImage(img,offset,offset,256-2*offset,256-2*offset,x+34,202,424,424);g.restore();
    const action=done?(r.score==null?"Decision limit":r.score+" / 10    ·    "+(r.score===10?"Filled":"Incomplete")):
      a?(a.choice==="return"?"Return to source":"Carry to target"):(phases[f.phase]||"In motion")+(f.column?"   ·   "+f.column:"");
    text(action,mid,668,30,done&&r.score!==10?red:c,700,"center",462);
    const note=done?r.end+" STEPS  /  "+r.returns+" RETURNS  /  "+(r.outside==null?"NO SCORE":r.outside+" OUTSIDE"):
      a?"WRIST   /   COLUMN "+a.column:"FRONT CAMERA";
    mono(note,mid,699,17,grey,"center",463);
  }
  rect(44,742,1512,4,"#385566",2);if(step)rect(44,742,1512*step/end,4,colors[2],2);
  const footer=step===end?"The target must be full and stable. The outside count tracks cookies left outside both trays.":
    step===first&&fresh?"Mild applies one third of the severe pose offset. The normal grasp has no injected error.":
    step===first&&fixed?"Both RGB rules compare the leading edges of five strips in the same wrist view.":
    step===first?"The fixed policy always rejects its first two lifts. The other methods inspect the wrist image.":
    step>=Math.min(...runs.map(r=>r.end))?"Completed episodes hold their final frame while the remaining episodes continue.":explanation;
  text(footer,44,798,27,white,500);
  text("Recorded MuJoCo cameras    /    Aligned by control step    /    Edited holds    /    Wrist views shown at 2×",44,854,23,grey,400);
}
async function render(){
  const tmp=target+".part.mp4";
  const ff=spawn("ffmpeg",["-v","error","-y","-f","rawvideo","-pix_fmt","rgba","-s",W+"x"+H,"-r",String(fps),"-i","pipe:0","-an","-c:v","libx264","-crf","17","-threads","2","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",tmp],{stdio:["pipe","ignore","inherit"]});
  const done=once(ff,"close");
  for(const t of order){
    await draw(t);
    if(t===first||t===end)fs.writeFileSync(join(dest,key+(t===first?"-lift":"-result")+".png"),canvas.toBuffer("image/png"));
    const duration=t===0?1.3:t===first?4:t===end?3.6:times.includes(t)?1.4:0;
    const data=canvas.data();
    for(let j=0;j<Math.max(1,Math.round(fps*duration));j++)if(!ff.stdin.write(data))await once(ff.stdin,"drain");
  }
  ff.stdin.end();assert.equal((await done)[0],0);
  fs.renameSync(tmp,target);
}
render().catch(e=>{console.error(e);process.exitCode=1});

/**
 * Export a presentation clip from the actual simulator stream and timed events.
 * This reads files only. It cannot connect to the console or operate the arm.
 * Usage: node skydive_live/replay.cjs <episode-folder> [speed] [--edited]
 */
const fs = require("node:fs");
const {join} = require("node:path");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const {createCanvas, loadImage} = require("@napi-rs/canvas");

const folder = process.argv[2];
const speed = Number(process.argv[3] || 1);
const edited = process.argv.includes("--edited");
assert(folder && speed > 0 && speed <= 8, "Pass an episode folder and optional speed (0, 8]");
const read = name => fs.readFileSync(join(folder, name), "utf8").trim().split("\n").map(JSON.parse);
const trace = read("trace.jsonl");
const shots = read("stream.jsonl");
const frames = trace.filter(e => ["frame","result"].includes(e.kind));
const start = trace[0], result = frames.at(-1);
const tilt = start.study === "tilt";
const scripted = tilt && start.operator === "UI test";
const ablation = start.protocol?.startsWith("abl-");
const secondary = start.protocol?.startsWith("sec-");
const fixedRetry = /^(abl|sec)-always$/.test(start.protocol);
const foreground = /^(abl|sec)-foreground$/.test(start.protocol);
const oneLook = secondary && start.protocol.endsWith("-once");
const rulePixels = start.protocol?.match(/^gen(16|20)-rule$/)?.[1] ?? start.protocol?.match(/^abl-rule(16|20)$/)?.[1];
const rgbRule = start.protocol?.endsWith("rule") || foreground || Boolean(rulePixels);
const budgetStop=trace.at(-1).kind==="stop" && result.gate==="pick" && result.ticket===15;
const stopped=trace.at(-1).status==="stopped"||budgetStop;
if(budgetStop && shots.length===frames.length-1){
  const jpg=key=>fs.readFileSync(join(folder,"decision-15-"+key+".jpg")).toString("base64");
  shots.push({elapsed:result.elapsed,step:result.step,front:jpg("front"),detail:jpg("source")});
}
assert(result.kind==="result" || stopped, "Wait until the episode finishes");
assert.equal(shots.length, frames.length);
const digest = value => crypto.createHash("sha256").update(value).digest("hex");
for (const [i,f] of frames.entries()) {
  assert.equal(shots[i].elapsed,f.elapsed);
  assert.equal(shots[i].step, f.step ?? f.steps);
  if (f.images) {
    assert.equal(digest(shots[i].front),f.images.front);
    assert.equal(digest(shots[i].detail),f.gate==="pick"?f.images.source:f.images.wrist);
  }
}
const clicks = trace.filter(e => e.kind==="click");
const replies = trace.filter(e => e.kind==="accepted");
const gates = frames.filter(e=>e.gate && !(stopped && e===result));
const audits = trace.filter(e=>e.kind==="decision_audit"||e.kind==="lift_audit");
assert.equal(gates.length, clicks.length);
assert.equal(gates.length, replies.length);
for (const [i,g] of gates.entries()) {
  assert(g.choices.includes(clicks[i].choice));
  assert.equal(clicks[i].choice,replies[i].choice);
  for (const e of [clicks[i],replies[i]]) {
    assert.equal(e.ticket,g.ticket);
    assert.equal(e.step,g.step);
    assert(e.elapsed>=g.elapsed);
  }
}

const W=1536, H=864, FPS=15;
const canvas=createCanvas(W,H), ctx=canvas.getContext("2d");
const ink="#f3f8f7", grey="#a6bfbe", mint="#79edc6", amber="#ffce82", bg="#0d171b", panel="#18292f";
const box=(x,y,w,h,color,radius=0)=>{
  ctx.fillStyle=color;
  ctx.beginPath();ctx.roundRect(x,y,w,h,radius);ctx.fill();
};
const text=(s,x,y,size,color=ink,weight=600,align="left",font="Arial")=>{
  ctx.textAlign=align;ctx.fillStyle=color;ctx.font=weight+" "+size+"px "+font;
  ctx.fillText(String(s),x,y);
};
const mono=(s,x,y,color=grey,align="left")=>text(s,x,y,19,color,600,align,"Menlo");
const name=({choice:c})=>c==="carry"?"Carry to target":c==="return"?"Return to source":"Pick "+c;
function camera(image,x,y,side,source=false,zoom=1){
  const h=side*image.height/image.width, top=y+(side-h)/2;
  ctx.save();ctx.beginPath();ctx.roundRect(x,y,side,side,12);ctx.clip();
  ctx.drawImage(image,x-side*(zoom-1)/2,top-h*(zoom-1)/2,side*zoom,h*zoom);
  ctx.restore();
  if(source)for(let i=0;i<4;i++){
    const middle=x+(i+.5)*side/4;
    box(middle-24,y,48,32,panel,8);
    text("ABCD"[i],middle,y+24,23,ink,700,"center");
    if(i>0) {
      ctx.save();ctx.strokeStyle="#ffffffaa";ctx.setLineDash([6,6]);ctx.beginPath();
      ctx.moveTo(x+i*side/4,top);ctx.lineTo(x+i*side/4,top+h);ctx.stroke();ctx.restore();
    }
  }
}
const phase={
  retreat_source:"Backing off",open_source:"Opening grip",clear_source:"Clearing tray",
  observe:"Finding trays",approach:"Approaching",pre_close:"Setting grip",descend:"Descending",
  close:"Grasping",lift:"Lifting",check_lift:"Checking load",move_to_slot:"Transferring",
  lower:"Lowering",open:"Releasing",retract:"Retracting",check_release:"Checking tray",
  return_high:"Returning",return_low:"Putting back",
};
function draw(front,detail,f,t){
  const interrupted=stopped&&f===result;
  const done=f.kind==="result"||interrupted, source=f.gate==="pick";
  const decisions=clicks.filter(c=>c.elapsed<=t);
  const pending=!done&&f.gate && !decisions.some(c=>c.ticket===f.ticket);
  const selected = !done&&f.gate && !pending;
  const title=interrupted?"Stopped":done?(f.success?"Success":"Incomplete"):pending?(source?"Select column":"Inspect lift"):selected?name(decisions.at(-1)):(phase[f.phase]||f.phase);
  const accent=pending||done&&!f.success?amber:mint;
  box(0,0,W,H,bg);
  box(42,38,66,50,mint,10);
  text("A3",75,74,31,bg,700,"center");
  const headline=oneLook?"One look, then fixed retries":fixedRetry?"Always retry twice":foreground?"Foreground RGB   /   16 px":
    rulePixels?"RGB rule   /   "+rulePixels+" px threshold":rgbRule?"RGB rule checks the load":scripted?"V1 with no visual veto":tilt?"Skydive checks grasp alignment":
    start.trial?"Can Skydive spot a short grasp?":"Vision-guided packing";
  text(headline,130,76,40);
  mono((edited?"EDITED REPLAY   /   MOTION ":"SIMULATION REPLAY   /   ")+speed+"×   /   SEED "+start.seed,1494,72,grey,"right");
  const zoom=tilt && f.gate==="lift"?2:1;
  for(const [x,label] of [[42,"FRONT CAMERA"],[588,source?"SOURCE TRAY   /   FRONT RGB":zoom>1?"LEFT WRIST   /   2× CENTER CROP":"LEFT WRIST"]]){
    box(x,126,526,572,panel,18);mono(label,x+18,164);
  }
  camera(front,60,189,490);
  camera(detail,606,189,490,source,zoom);
  box(1134,126,360,572,panel,18);
  mono((rgbRule?"RGB RULE":scripted?"SCRIPT":start.operator.toUpperCase())+"   /   "+(done?"RESULT":pending?"PAUSED":selected?"DECISION":"MOTION"),1156,164,accent);
  text(title,1156,222,35,selected&&decisions.at(-1).choice==="return"?amber:ink,700);
  const audit=f.gate==="lift" && audits.find(a=>a.step===f.step);
  const angle=audit && tilt && audit.angles_deg.length?Math.max(...audit.angles_deg):null;
  const note=interrupted?"No score":angle!==null?audit.ids.length+" lifted   /   "+angle.toFixed(2)+"° tilt":audit?"Planned "+f.planned+"   /   Lifted "+audit.ids.length:
    done?f.score+" / "+f.goal+" cookies":pending?(source?"Read the tray":"Check the gripper"):f.column?"Source column "+f.column:"Controller active";
  text(note,1156,261,24,audit && (audit.ids.length!==f.planned||angle>25)?amber:accent);
  box(1156,296,316,2,"#385055");
  mono("DECISIONS",1156,339);
  const rows=decisions.map(c=>({step:c.step,label:name(c)}));
  if(pending)rows.push({step:f.step,label:"Waiting…",pending:true});
  rows.slice(-5).forEach((row,i)=>{
    let y=390+i*58;
    mono(String(row.step).padStart(4,"0"),1156,y);
    text(row.label,1226,y,24,row.pending?amber:mint,600);
  });
  box(42,732,1452,6,"#34474e",3);
  box(42,732,1452*(t-frames[0].elapsed)/(result.elapsed-frames[0].elapsed),6,mint,3);
  mono("STEP "+String(f.step??f.steps).padStart(4,"0")+"   /   "+t.toFixed(1)+" S ELAPSED",42,788,ink);
  mono("MUJOCO   /   "+start.task.toUpperCase().replaceAll("-"," ")+"   /   "+start.run.toUpperCase(),1494,788,grey,"right");
  const condition=start.profile?.startsWith("mild_")?"Mild "+start.profile.slice(5):start.profile;
  const caption=secondary?"Replacement condition   /   "+(condition==="single"?"No new fault":condition)+"     ·     Recorded cameras, edited waits. Counts and angles added after the trial.":
    ablation?"Condition   /   "+condition+"     ·     Camera replay with edited waits. Counts and angles added after the trial.":
    tilt?(edited?"Edited pauses. ":"Recorded timing. ")+
    "Counts and angles added after the run. "+(start.tilt_pick?"One simulated pose disturbance.":"Undisturbed control.")+
    (rgbRule?" Scripted wrist RGB rule.":scripted?" Scripted Carry requests.":" Live Skydive decisions."):
    edited?"Camera replay with edited pauses. Lift counts added after the run from object motion.":"Recorded simulator cameras and timestamped decisions";
  text(caption,42,827,21,grey,400);
}
function timeline(){
  const times=[];
  const advance=(a,b)=>{ for(let t=a;t<b;t+=speed/FPS)times.push(t) };
  let last=frames[0].elapsed;
  // Preserve every moving interval. Hold the original observation for readability.
  if(edited)for(const [i,g] of gates.entries()){
    advance(last,g.elapsed);
    const click=clicks[i].elapsed;
    const pause=g.gate==="lift"?1.4:0.85;
    for(let n=0;n<Math.round(FPS*pause);n++) times.push(g.elapsed);
    for(let n=0;n<Math.round(FPS*1.1);n++) times.push(click);
    last=click;
  }
  advance(last,result.elapsed);
  return times.concat(Array(2*FPS).fill(result.elapsed));
}
async function encode(){
  const target=join(folder,(edited?"edited-":"replay-")+speed+"x.mp4");
  assert(!fs.existsSync(target),"Choose a new output file or speed");
  const ff=spawn("ffmpeg",["-hide_banner","-loglevel","error","-n","-f","rawvideo","-pixel_format","rgba",
    "-video_size",W+"x"+H,"-framerate",FPS,"-i","pipe:0","-an","-c:v","libx264","-pix_fmt","yuv420p",
    "-preset","veryfast","-crf","17","-threads","2","-movflags","+faststart",target],{stdio:["pipe","ignore","inherit"]});
  const end=once(ff,"close");
  let idx=-1, front, detail;
  for(const t of timeline()){
    let prev=idx;
    while(idx+1<frames.length && frames[idx+1].elapsed<=t)idx++;
    if(prev!==idx){
      [front,detail]=await Promise.all(["front","detail"].map(k=>loadImage(Buffer.from(shots[idx][k],"base64"))));
    }
    draw(front,detail,frames[idx],t);
    if(!ff.stdin.write(canvas.data()))await once(ff.stdin,"drain");
  }
  ff.stdin.end();
  const [code]=await end;
  assert.equal(code,0);
  console.log(target,{packets:shots.length, actions:clicks.map(name), score:result.score});
}
encode().catch(error=>{console.error(error);process.exitCode=1});

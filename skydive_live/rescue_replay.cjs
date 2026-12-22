/** Three-way case study from the measured, seed-matched camera streams. */
const fs = require("node:fs");
const {join} = require("node:path");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const assert = require("node:assert/strict");
const {createCanvas, loadImage} = require("@napi-rs/canvas");

const dir = process.argv[2];
const report = JSON.parse(fs.readFileSync(join(dir, process.argv[3] || "comparison.json")));
const names = ["V1 direct", "RGB rule", "Skydive"];
const colors = ["#ffbc86", "#aac6ff", "#79edc6"];
const bg = "#09161c", panel = "#172931", white = "#f3f8fa", grey = "#b0c3cf";
const W = 1600, H = 900, fps = 16;
const canvas = createCanvas(W,H), g=canvas.getContext("2d");
function text(msg,x,y,size,color=white,weight=600,align="left",font="Arial",width=W-80){
  g.fillStyle=color; g.textAlign=align; g.font=weight+" "+size+"px "+font;
  assert(g.measureText(msg).width<=width,msg); g.fillText(msg,x,y);
}
function mono(s,x,y,color=grey,align="left",size=19) {
  text(s,x,y,size,color,600,align,"Menlo");
}
function box(x,y,w,h,color,r=0){
  g.fillStyle=color; g.beginPath(); g.roundRect(x,y,w,h,r); g.fill();
}
const outcomes = ["direct","rule","skydive"].map(method=>
    report.runs.find(r=>r.method===method&&r.seed===20020&&r.condition==="stress"));
const [v1,rule,live] = outcomes;
assert.deepEqual(outcomes.map(r=>r.score),[9,10,10]);
assert(outcomes.every(r=>r.first_state===v1.first_state && r.v1_phase==="move_to_slot" && r.contact_ok));
assert(rule.veto && live.veto && live.same_ids_regrasped && live.switched && live.original_delivered===0);
assert.equal(v1.fault_endpoint,"outside");
assert.deepEqual(rule.attempts[2].rgb_edges,[90,90,90,90,109]);
assert.equal(live.attempts[2].max_x_offset_mm,0.123);
const episodes = outcomes.map(r=>{
  const read = name=>fs.readFileSync(join(dir,"..",r.run,name+".jsonl"),"utf8").trim().split("\n").map(JSON.parse);
  const trace=read("trace");
  const frames=trace.filter(o=>o.kind==="frame"||o.kind==="result");
  const shots=read("stream");
  assert.equal(frames.length,shots.length);
  for (const [i,f] of frames.entries()){
    assert.equal(f.elapsed,shots[i].elapsed); assert.equal(f.step??f.steps,shots[i].step);
    Object.assign(f,shots[i]);
  }
  const lifts=frames.filter(f=>f.gate==="lift");
  const inspections=trace.filter(t=>t.kind==="decision_audit");
  return {frames,lifts,inspections,plans:trace.filter(t=>t.kind==="plan"),r};
});
for(const e of episodes)assert.equal(e.lifts[0].detail,episodes[0].lifts[0].detail);
for(const k of [1,2]){
  assert.equal(episodes[1].lifts[k].detail,episodes[2].lifts[k].detail);
  assert.equal(episodes[1].inspections[k].state_sha256,episodes[2].inspections[k].state_sha256);
}
const phases={
  observe:"Scanning trays",approach:"Approaching",pre_close:"Aligning",descend:"Descending",
  close:"Grasping",lift:"Lifting",check_lift:"Checking grasp",move_to_slot:"Transferring",
  lower:"Lowering",open:"Releasing",retract:"Retracting",check_release:"Checking tray",
  return_high:"Returning",return_low:"Putting back",open_source:"Releasing",clear_source:"Clearing tray",full:"Checking score"
};
async function feed(f,key,x,y,w,zoom=1){
  const im=await loadImage(Buffer.from(f[key],"base64"));
  const size=Math.min(im.width,im.height)/zoom;
  g.save();g.beginPath();g.roundRect(x,y,w,w,10);g.clip();
  g.drawImage(im,(im.width-size)/2,(im.height-size)/2,size,size,x,y,w,w);
  g.restore();
}
const cues=[
  [0, 1.1, "One task, three decisions about when to carry", "The arm must place ten cookies in the target tray. All three runs start in column B."],
  [125, 3.5, "The contact check accepts all five", "The middle cookie was tilted 50° and shifted 18 mm once. All three left wrist images match."],
  [191, 1.1, "Both visual methods request a second grasp", "V1 places the first batch. The other arms return to the same source rows."],
  [295, 3.2, "The second grasp still looks uneven", "All five original IDs are back in the gripper. One center is still 37.4 mm out of line along X."],
  [359, 1.8, "Both visual methods switch to column C", "The instruction allows switching columns after two returns. Both methods use that option."],
  [484, 4.1, "Same wrist image, different decisions", "The rule reads a 19 px edge difference against a 16 px limit. Skydive approves this grasp."],
  [652, 1.4, "One extra attempt for the RGB rule", "The RGB rule now approves column C. Skydive is already working on the second delivery."],
  [805, 1.7, "Skydive completes the target", "The direct run ended one cookie short. The RGB rule still has one delivery in progress."],
  [972, 4.0, "Both visual methods recover the task", "Skydive saves 167 steps versus the RGB rule here. Both use different cookies to fill the target."]
];
const last=cues.at(-1)[0];
async function paint(t,hold){
  let [at,,title,caption]=cues.findLast(c=>c[0]<=t);
  if(!hold){
    if(t<125){title="The same controller lifts five cookies";caption="The same V1 controller handles grasping, contact checks and placement in every run."}
    else if(t<295){title="Carry immediately or put the load back?"; caption="The two visual checks override a transfer that V1 would have allowed."}
    else if(t<484){title="Return again and change columns";caption="The arm releases the batch. A fresh decision selects a different group."}
    else {title="The extra return costs time";caption="Finished runs hold their final frame while the other arms continue."}
  }
  box(0,0,W,H,bg);
  mono("A3   /   MUJOCO                                   PAIRED STRESS TEST",44,45,colors[2], "left",18);
  mono("SEED 20020    /    STEP "+String(t).padStart(3,"0"),1556,45,grey,"right",18);
  text(title,43,108,47,white,700);
  for(const [i,e] of episodes.entries()){
    const x=44+i*510, mid=x+246, color=colors[i];
    const done=t>=e.r.steps;
    const lift=hold && e.lifts.find(f=>f.step===t);
    const pick=hold && e.plans.find(p=>p.step===t);
    const f=lift || e.frames.findLast(f=>f.step<=t);
    const plan=e.plans.findLast(p=>p.step<=t);
    const choice=lift && e.r.attempts.find(a=>a.step===t).choice;
    box(x,141,492,575,panel,16);
    text(names[i],x+23,187,32,color,700);
    mono("STEP "+f.step,x+468,184,grey,"right",18);
    await feed(f,lift?"detail":"front",x+35,207,422,lift?2:1);
    const main=done?e.r.score+" / 10   ·   "+(e.r.success?"Success":"Failed"):
      lift?(choice==="return"?"Return to source":"Carry to target"):
      pick?"Select column "+pick.column:(phases[f.phase]||"In motion")+"  ·  "+plan.column;
    text(main,mid,672,30,color,700,"center","Arial",472);
    const legend=done?e.r.steps+" STEPS   /   "+e.r.returns+" RETURNS":
      lift?"LEFT WRIST    /    2× CROP":"FRONT CAMERA";
    mono(legend,mid,700,grey,"center",17);
  }
  box(44,741,1512,4,"#344950",2);box(44,741,1512*t/last,4,colors[2],2);
  text(caption,44,799,28,white,500,"left","Arial",1512);
  text("Recorded simulator cameras    /    Synced by controller step    /    Edited holds    /    Measurements added after the run",44,858,22,grey,400);
}
async function render(){
  const target=join(dir,"matched.mp4");
  assert(!fs.existsSync(target), "Choose a fresh output directory");
  const ff=spawn("ffmpeg",["-v","error","-n","-f","rawvideo","-pix_fmt","rgba","-s",W+"x"+H,
    "-r",String(fps),"-i","pipe:0","-an","-c:v","libx264","-crf","17","-threads","2",
    "-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",target],{stdio:["pipe","ignore","inherit"]});
  const done=once(ff,"close");
  const points=new Set(cues.map(c=>c[0]));
  for(let step=0;step<=last;step+=4)points.add(step);
  for(const t of [...points].sort((a,b)=>a-b)){
    const cue=cues.find(c=>c[0]===t);
    await paint(t,Boolean(cue));
    if([125,295,484,972].includes(t))fs.writeFileSync(join(dir,"step-"+t+".png"),canvas.toBuffer("image/png"));
    const frame=canvas.data();
    for(let k=0;k<(cue?Math.round(cue[1]*fps):1);k++)
      if(!ff.stdin.write(frame))await once(ff.stdin,"drain");
  }
  ff.stdin.end();assert.equal((await done)[0],0);
}
render().catch(error=>{console.error(error);process.exitCode=1});

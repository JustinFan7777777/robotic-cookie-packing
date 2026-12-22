/** A matched first transfer. All moving images come from the two simulator streams. */
const fs = require("node:fs");
const {join} = require("node:path");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const {createCanvas, loadImage} = require("@napi-rs/canvas");
const assert = require("node:assert/strict");
const dir = process.argv[2];
const report = JSON.parse(fs.readFileSync(join(dir,"comparison.json")));
const pair = report.pairs[0];
assert(pair.same_objects_corrected_and_carried && pair.perturbed_attempt === 1);
assert(pair.scripted_branch === "move_to_slot" && pair.live_branch === "return_high");
function episode(id){
  const read = file=>fs.readFileSync(join(dir,"..",id,file+".jsonl"),"utf8").trim().split("\n").map(JSON.parse);
  const packets=read("trace").filter(x=>x.kind==="frame"||x.kind==="result");
  const shots=read("stream");
  assert.equal(packets.length,shots.length);
  const frames=packets.map((p,i)=>{
    assert.equal(p.elapsed,shots[i].elapsed);
    return {...shots[i],phase:p.phase,gate:p.gate};
  });
  const first=frames.find(f=>f.gate==="lift");
  const summary=report.runs.find(x=>x.run===id);
  const last=frames.find(f=>f.gate==="pick" && f.step>summary.attempts.at(-2).step);
  assert(last && first.step===pair.step);
  return {frames,first,last,summary};
}
const left=episode(pair.scripted), right=episode(pair.live);
assert.equal(left.first.detail,right.first.detail);
assert.deepEqual(right.summary.actions,["A","return","A","carry","C","carry"]);
const retry=right.summary.attempts[1];
const pick=right.summary.attempts[0].retry.pick_step;
const W=1600,H=900,fps=20;
const canvas=createCanvas(W,H),g=canvas.getContext("2d");
const mint="#81e8c2",amber="#ffd193",white="#f5faf9",grey="#b2c8ca",dark="#0e191e",panel="#192d33";
function text(msg,x,y,size,color=white,weight=600,align="left",font="Arial",width=W-100){
  g.fillStyle=color;g.textAlign=align;g.font=weight+" "+size+"px "+font;
  assert(g.measureText(msg).width<=width,msg);g.fillText(msg,x,y);
}
function box(x,y,w,h,color,r=0){g.fillStyle=color;g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}
async function image(frame,detail,x,y,w){
  const key=detail?"detail":"front";
  if(!frame[key+"Image"]) frame[key+"Image"]=await loadImage(Buffer.from(frame[key],"base64"));
  const im=frame[key+"Image"],s=detail?im.width/2:im.width;
  g.save();g.beginPath();g.roundRect(x,y,w,w,10);g.clip();
  g.drawImage(im,(im.width-s)/2,(im.height-s)/2,s,s,x,y,w,w);g.restore();
}
async function draw(stage,step){
  box(0,0,W,H,dark);
  const intro=stage==="lift",check=stage==="recheck",end=stage==="score";
  const title=intro?"The same five cookies pass the contact check":
    check?"The same five line up after regrasp":
    end?"What did the extra inspection change?":"One decision changes the arm’s next move";
  text(title,48,78,52);
  text("A3    /    SEED 20000",1552,72,22,mint,600,"right","Menlo");
  for(const [i,e] of [left,right].entries()){
    const x=48+i*764,mid=x+370;
    const held=step>=e.last.step;
    const f=end?e.frames.at(-1):intro?e.first:check&&i?
      e.frames.find(p=>p.gate==="lift" && p.step===retry.step):
      held?e.last:e.frames.findLast(p=>p.step<=step);
    const accent=i?mint:amber;
    box(x,119,740,628,panel,16);
    text(i?"SKYDIVE    /    LIVE CHOICE":"V1    /    SCRIPTED CARRY",x+28,166,23,accent,600,"left","Menlo");
    text("STEP "+f.step,x+711,166,22,grey,500,"right","Menlo");
    await image(f,intro||(check&&i),mid-218,191,436);
    let label;
    if(end)label=e.summary.score+" / "+e.summary.goal+" stable cookies   ·   "+e.summary.steps+" steps";
    else if(intro)label=i?"Return to source":"Carry to target";
    else if(held)label="First transfer complete";
    else if(check&&i)label="Carry approved   ·   "+retry.max_tilt_deg.toFixed(2)+"° tilt";
    else if(i&&step<pick)label="Returning the load";
    else if(i&&step===pick)label="Column A selected again";
    else if(i&&step<retry.step)label="Regrasping the same cookies";
    else label="Transferring to the target";
    text(label,mid,691,35,accent,700,"center","Arial",708);
    text(intro||check&&i?"LEFT WRIST    /    2× CROP":held&&!end?"FRONT    /    HELD FRAME":"FRONT CAMERA",mid,727,18,grey,600,"center","Menlo");
  }
  const line=end?"Final scores include the second transfer. The visual branch used "+pair.extra_steps+" additional control steps.":
    intro?"Identical left wrist images at step "+pair.step+". The middle cookie was tilted "+pair.max_deg.toFixed(2)+"° and shifted in simulation.":
    check?"Post-run verification matched object IDs "+retry.raised_ids.join(", ")+" before and after the return.":
    "The arm on the left pauses after its first transfer so the regrasp on the right stays visible.";
  text(line,48,809,30,white,500);
  text("MuJoCo camera replay   /   2× simulation time   /   edited holds   /   measurements added after the run",48,860,23,grey,400);
}
async function render(){
  const out=join(dir,"matched-replay.mp4");
  assert(!fs.existsSync(out));
  const ff=spawn("ffmpeg",["-v","error","-n","-f","rawvideo","-pix_fmt","rgba","-s",W+"x"+H,"-r",String(fps),"-i","pipe:0","-an","-c:v","libx264","-crf","17","-threads","2","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",out],{stdio:["pipe","ignore","inherit"]});
  const done=once(ff,"close");
  async function shot(stage,step,duration=1/fps){
    await draw(stage,step);
    const buf=canvas.data();
    for(let n=0;n<Math.round(duration*fps);n++)if(!ff.stdin.write(buf))await once(ff.stdin,"drain");
  }
  await shot("lift",pair.step,3.8);
  for(let t=pair.step+2;t<right.last.step;t+=2){
    if(t===pick || t===pick+1)await shot("pick",pick,1.4);
    if(t===retry.step||t===retry.step+1)await shot("recheck",retry.step,3.2);
    await shot("motion",t);
  }
  await shot("motion",right.last.step,1.2);
  await shot("score",right.summary.steps,4);
  ff.stdin.end();assert.equal((await done)[0],0);
}
render().catch(err=>{console.error(err);process.exitCode=1});

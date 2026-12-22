/** Synchronized four-way comparison from recorded camera streams. */
const fs=require("node:fs"), {join,dirname}=require("node:path"),assert=require("node:assert/strict");
const {spawn}=require("node:child_process"),{once}=require("node:events");
const {createCanvas,loadImage}=require("@napi-rs/canvas");
const [root,key,...ids]=process.argv.slice(2);
const labels=["Fixed retries","One look","Foreground RGB","Skydive"];
const methods=["always","once","foreground","skydive"];
const colors=["#ffd08a","#d3bbff","#93bdfb","#75e5c1"];
const names={lean:"Tilt and shift",single:"No additional fault",slide:"Sideways slip",reverse:"Reverse tilt",shift:"Off-center shift",edge:"Outer tilt",offset:"Offset tilt"};
const phases={observe:"Scanning",approach:"Approaching",pre_close:"Aligning",descend:"Descending",close:"Grasping",lift:"Lifting",check_lift:"Inspecting",move_to_slot:"Carrying",lower:"Lowering",open:"Placing",retract:"Retracting",check_release:"Checking tray",return_high:"Returning",return_low:"Putting back",open_source:"Releasing",clear_source:"Clearing tray",full:"Checking score",hold:"Holding",retreat_source:"Backing off"};
const dest=join(root,"comparisons");
fs.mkdirSync(dest,{recursive:true});
const file=join(dest,key+".mp4");
assert(!fs.existsSync(file));
function read(id,index){
 const load=n=>fs.readFileSync(join(dirname(root),id,n+".jsonl"),"utf8").trim().split("\n").map(JSON.parse);
 const trace=load("trace"),stream=load("stream"),header=trace[0];
 assert.equal(header.protocol,"sec-"+methods[index]);
 assert.equal(header.run,id);
 assert.equal(header.seed+"-"+header.profile,key);
 assert.equal(trace.at(-1).kind,"closed");
 const frames=trace.filter(e=>["frame","result"].includes(e.kind));
 assert.equal(frames.length,stream.length);
 const f=new Map(),lift=new Map(),declared=trace.filter(e=>e.kind==="accepted");
 const checks=trace.filter(e=>e.kind==="controller");
 const result=trace.find(e=>e.kind==="result"),audit=trace.find(e=>e.kind==="terminal_audit");
 assert(result||trace.some(e=>e.kind==="limit"));
 for(const [i,r]of frames.entries()){
  const frame=stream[i],step=r.step??r.steps;
  assert.equal(frame.step,step);assert.equal(frame.elapsed,r.elapsed);
  Object.assign(frame,{phase:r.phase,column:r.column});
  f.set(step,frame);
  if(r.gate==="lift"){
    const a=declared.find(e=>e.ticket===r.ticket);
    if(!a)continue;
    const check=checks.find(e=>e.ticket===r.ticket);
    assert.equal(a.step,step);
    assert.equal(a.choice,check.choice);
    lift.set(step,{...frame,action:a.choice,attempt:check.attempt});
  }
 }
 const end=stream.at(-1).step;
 return {f,lift,header,end,score:result?.score,success:result?.success,
         outside:audit?.metrics.outside_cookie_ids.length,events:trace.filter(e=>e.kind==="perturbation")};
}
const group=ids.map(read);
assert.equal(group.length,4);
const seed=group[0].header.seed,p=group[0].header.profile;
const end=Math.max(...group.map(r=>r.end));
const gates=new Set(group.flatMap(r=>[...r.lift.keys()]));
const points=new Set([0,end,...gates]);
for(let i=0;i<end;i+=4)points.add(i);
const W=1920,H=1080,FPS=16,canvas=createCanvas(W,H),g=canvas.getContext("2d");
const white="#eff7fa",muted="#b3c9d6",green=colors[3],red="#ffb08c";
function rect(x,y,w,h,c,r=0){g.fillStyle=c;g.beginPath();g.roundRect(x,y,w,h,r);g.fill();}
function text(s,x,y,size,color=white,weight=600,align="left",max=1816,font="Arial"){
 g.fillStyle=color;g.textAlign=align;g.font=weight+" "+size+"px "+font;
 assert(g.measureText(s).width<=max,s);g.fillText(s,x,y);
}
function mono(s,x,y,size=20,c=muted,align="left",max=1816){text(s,x,y,size,c,600,align,max,"Menlo");}
async function draw(step){
 rect(0,0,W,H,"#0a151f");
 const decisions=group.map(r=>r.lift.get(step)).filter(Boolean);
 const final=step===end,third=decisions.some(e=>e.attempt===3);
 mono("A3   /   REPLACEMENT GRASP   /   "+names[p].toUpperCase(),48,52,23,green);
 mono("SEED "+seed+"   /   STEP "+String(step).padStart(4,'0'),1874,52,22,muted,"right");
 const question=final?"Did each policy fill the target?":third?"The arm switched columns. Is this grasp stable?":
    decisions.some(e=>e.attempt===1)?"A tilted cookie passes the initial lift check":decisions.length?
    "What did each operator choose?":"Follow each grasp through to placement";
 text(question,48,131,53,white,700);
 for(const [i,r] of group.entries()){
   const x=48+459*i,mid=x+222,a=r.lift.get(step),done=step>=r.end;
   let k=Math.min(step,r.end);
   while(!r.f.has(k)&&k>0)--k;
   const f=a||r.f.get(k);
   const color=colors[i];
   rect(x,173,444,653,"#152836",18);
   text(labels[i],mid,231,36,color,700,"center",425);
   const pic=await loadImage(Buffer.from(a?f.detail:f.front,"base64"));
   const d=a?64:0;
   g.save();g.beginPath();g.roundRect(x+18,258,408,408,10);g.clip();
   g.drawImage(pic,d,d,256-2*d,256-2*d,x+18,258,408,408);g.restore();
   const action=done?(r.score==null?"Decision limit":r.score+" / 10   ·   "+(r.success?"Success":"Incomplete")):
      a?(a.action==="carry"?"Carry to target":"Return to source"):phases[f.phase]||"In motion";
   text(action,mid,721,31,done&&!r.success?red:color,700,"center",414);
   const returns=[...r.lift.values()].filter(e=>e.step<=step&&e.action==="return").length;
   mono(done?r.end+" STEPS    "+(r.outside==null?"UNSCORED":r.outside+" OUTSIDE"):a?
      "WRIST   /   COLUMN "+a.column+"   /   LIFT "+a.attempt:"FRONT CAMERA   /   STEP "+k,mid,763,18,muted,"center",422);
   mono(returns+" RETURN"+(returns===1?"":"S")+" REQUESTED",mid,798,18,muted,"center",422);
 }
 rect(48,865,1821,5,"#345567",2);if(step)rect(48,865,1821*step/end,5,green,2);
 const count=group.filter(r=>r.events.some(e=>e.attempt===3)).length;
 const note=final?"A success requires a full, stable target. The outside count flags spills even when the target is full.":
    third?p==="single"?"Control trial. The new column receives no additional disturbance.":
    "The second disturbance was applied in "+count+" of 4 runs. The wrist views show the images at inspection.":
    decisions.some(e=>e.attempt===1)?"One look reads this first image only. Foreground RGB and Skydive inspect later grasps too.":
    step>=Math.min(...group.map(r=>r.end))?"Completed panels hold their final frame while the remaining arms continue.":
    "All four trials use the same V1 controller. Each policy chooses whether to carry or put the load back.";
 text(note,48,938,32,white,500);
 text("Recorded MuJoCo cameras    /    Synchronized control steps    /    Edited pauses    /    Wrist crops at 2×",48,1014,27,muted,400);
 return {third,final};
}
async function main(){
 const tmp=file+".part.mp4";
 const ff=spawn("ffmpeg",["-v","error","-y","-f","rawvideo","-pix_fmt","rgba","-s","1920x1080","-r",String(FPS),"-i","pipe:0","-an","-c:v","libx264","-crf","17","-preset","veryfast","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",tmp],{stdio:["pipe","ignore","inherit"]});
 const done=once(ff,"close");
 let n=0,firstThird=false;
 const cue=[];
 for(const t of [...points].sort((a,b)=>a-b)){
   const {third,final}=await draw(t);
   const seconds=final?4:third?5:t===Math.min(...gates)?2.8:gates.has(t)?1.6:t===0?1:0;
   if(third||final||gates.has(t)){
    const tag=final?"result":third&&!firstThird?"replacement":"lift-"+t;
    const png=key+"-"+tag+".png";
    if(third||final)fs.writeFileSync(join(dest,png),canvas.toBuffer("image/png"));
    if(third)firstThird=true;
    cue.push({step:t,seconds:n/FPS,tag,actions:group.map(r=>r.lift.get(t)?.action??null)});
   }
   const data=canvas.data();
   for(let i=0;i<Math.max(1,Math.round(seconds*FPS));i++,n++)if(!ff.stdin.write(data))await once(ff.stdin,"drain");
 }
 ff.stdin.end();
 assert.equal((await done)[0],0);
 fs.writeFileSync(join(dest,key+".json"),JSON.stringify({ids,methods,cue,seconds:n/FPS},null,2)+"\n");
 fs.renameSync(tmp,file);
}
main().catch(e=>{console.error(e);process.exitCode=1;});

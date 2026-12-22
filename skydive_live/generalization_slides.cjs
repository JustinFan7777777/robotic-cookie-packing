/** Produce 16:9 slides from measured outcomes and original decision frames. */
const fs=require("node:fs"),{join}=require("node:path");
const {createCanvas,loadImage}=require("@napi-rs/canvas");
const assert=require("node:assert/strict");
const dir=process.argv[2];
const data=JSON.parse(fs.readFileSync(join(dir,process.argv[3]||"comparison.json")));
const {runs,counts,vs_rule}=data;
const W=1920,H=1080;
const canvas=createCanvas(W,H),g=canvas.getContext("2d");
const bg="#0a151f",card="#152836",line="#35505f",white="#ecf5fa",muted="#b8cbd7";
const yellow="#f6ce89",blue="#92befd",green="#78e5c1",red="#ffb38e";
const methods=["rule16","rule20","skydive"],names=["Rule 16 px","Rule 20 px","Skydive"],colors=[yellow,blue,green];
const profiles={reference:"Reference tilt",slide:"Sideways slip",offset:"Off-center tilt",reverse:"Reverse tilt"};
function text(s,x,y,size,color=white,weight=600,align="left",font="Arial",width=1792){
  g.fillStyle=color;g.textAlign=align;g.font=weight+" "+size+"px "+font;
  assert(g.measureText(String(s)).width<=width,s);g.fillText(String(s),x,y);
}
function mono(s,x,y,color=muted,align="left",size=22){
  text(s,x,y,size,color,600,align,"Menlo");
}
function box(x,y,w,h,c,r=0){
  g.beginPath();g.roundRect(x,y,w,h,r);g.fillStyle=c;g.fill();
}
function heading(series,title,note){
  box(0,0,W,H,bg);
  mono("A3   /   VISUAL GRASP RECOVERY",64,62,green);
  mono(series,1856,62,muted,"right");
  text(title,62,157,68);
  text(note,65,220,32,muted,400);
}
function save(name){fs.writeFileSync(join(dir,name+".png"),canvas.toBuffer("image/png"))}
function summary(){
  const seeds=runs.filter(r=>r.method==="rule16"&&r.condition==="stress");
  assert.equal(seeds.length,8);
  heading("MUJOCO    /    "+counts.stress.skydive.n+" OF 8 STRESS CASES PAIRED    /    "+counts.clean.skydive.n+" OF 2 CLEAN CHECKS PAIRED",
    "When does live visual inspection recover a task?",
    "Each seed starts with the rightmost eligible column. Both RGB rules use the same five scan strips.");
  const y=282;
  for(const [i,m] of methods.entries()){
    const x=64+i*605,a=counts.stress[m];
    box(x,y,582,193,card,19);
    text(names[i],x+28,y+48,34,colors[i],700);
    text(a.successes+"/"+a.n,x+26,y+139,76,white,700);
    text((100*a.rate).toFixed(1).replace(/\.0$/,"")+"%",x+546,y+130,58,colors[i],700,"right");
    text(a.contained+"/"+a.n+" also passed the no-spill check",x+29,y+173,24,muted,400);
  }
  mono("FINAL TARGET COUNT",64,539);
  const order=Object.keys(profiles).flatMap(p=>seeds.filter(r=>r.profile===p).sort((a,b)=>a.intended_column.localeCompare(b.intended_column)));
  for(const [i,r] of order.entries()){
    const x=368+i*187;
    if(i%2===0)text(profiles[r.profile],x+181,540,30,white,600,"center","Arial",360);
    mono(r.seed+" / "+r.intended_column,x+89,585,muted,"center",21);
    for(const [j,m] of methods.entries()){
      const row=runs.find(q=>q.method===m&&q.seed===r.seed);
      const top=610+j*74;
      if(i===0)text(names[j],64,top+42,32,colors[j],600);
      if(!row){
        box(x,top,176,62,card,10);
        text("Pending",x+88,top+42,25,muted,500,"center");
        continue;
      }
      const color=!row.success?red:row.contained_success?green:yellow;
      box(x,top,176,62,!row.success?"#412d28":row.contained_success?"#173c37":"#413b2c",10);
      text(row.status==="stopped"?"Stop":row.score+"/10"+(row.outside?" *":""),x+88,top+42,31,color,700,"center");
    }
  }
  text("* Cookie outside both trays at the end. Stop indicates an unscored decision limit, counted as an unsuccessful attempt.",64,883,27,muted,400);
  box(64,916,1792,2,line);
  const a=vs_rule.rule20;
  const count=(n,word)=>n+" "+word+(n===1?"":word==="loss"?"es":"s");
  text("Skydive vs 20 px     "+count(a.win,"win")+"     /     "+count(a.ties,"tie")+"     /     "+count(a.loss,"loss"),64,981,43);
  const clean=methods.map(m=>counts.clean[m].successes+"/"+counts.clean[m].n).join("    ");
  text("Clean checks in row order    "+clean,1856,979,26,muted,400,"right");
  text("Rates and paired outcomes include only stress cases with all three methods. Clean checks are separate.",64,1037,26,muted,400);
  save("results");
}
async function evidence(){
  heading("WRIST RGB   /   2× CROP   /   POST-RUN MEASUREMENTS",
    "Two ways an edge threshold can miss a bad grasp",
    "The stripes show where the fixed rule found each edge. The operator saw the original images without markers.");
  for(const [i,[seed,step]] of [[20101,135],[20102,308]].entries()){
    const x=64+908*i, y=275;
    const group=methods.map(m=>runs.find(r=>r.seed===seed&&r.method===m));
    const attempts=group.map(r=>r.attempts.find(a=>a.step===step));
    assert(attempts.every(a=>a.state_sha256===attempts[0].state_sha256));
    const a=attempts[1];
    assert.equal(a.edge_delta_px,i?19:0);
    assert.deepEqual(attempts.map(a=>a.choice),i?["return","carry","return"]:["carry","carry","return"]);
    box(x,y,884,625,card,20);
    mono("SEED "+seed+"   /   "+(i?"SECOND INSPECTION":"FIRST INSPECTION")+"   /   STEP "+step,x+32,y+49,green,"left",21);
    text(i?"A 19 px gap splits the rules":"The scan stops on the background",x+30,y+114,43,white,700,"left","Arial",824);
    const image=await loadImage(join(dir,"..",group[1].run,"decision-"+String(a.ticket).padStart(2,"0")+"-wrist.jpg"));
    const sx=x+31,sy=y+151,width=375;
    g.save();g.beginPath();g.roundRect(sx,sy,width,width,12);g.clip();
    g.drawImage(image,64,64,128,128,sx,sy,width,width);
    for(const [k,col] of [107,117,128,138,148].entries()){
      const xx=sx+(col-64+.5)*width/128, yy=sy+(a.rgb_edges[k]-64+.5)*width/128;
      box(xx-11,yy-4,22,8,bg,4);box(xx-9,yy-2,18,4,green,2);
    }
    g.restore();
    mono("DETECTED ROWS",x+442,y+186);
    text(a.rgb_edges.join("  "),x+442,y+236,30,white,600,"left","Menlo",420);
    box(x+442,y+263,404,2,line);
    for(const [j,r] of group.entries()){
      const at=y+320+j*80;
      text(names[j],x+442,at,26,colors[j]);
      text(attempts[j].choice==="carry"?"Carry":"Return",x+659,at,26,white,500,"center");
      text(r.score+"/10",x+848,at,26,white,700,"right");
      if(j===2)text(r.outside+" outside at the end",x+848,at+38,24,muted,400,"right");
    }
    text(i?"The arm retries once, then selects column B.":"Skydive returns twice and switches to column C.",x+31,y+588,29,white,500,"left","Arial",827);
  }
  text("Both 20 px runs reached 10/10 on same-seed reruns without the injected disturbance.",64,979,37,white,600);
  text("The arm fills the target using replacement cookies. Seed 20101 still leaves a cookie outside the trays.",64,1032,29,muted,400);
  save("decision-cases");
}
async function recovery(){
  const group=methods.map(m=>runs.find(r=>r.method===m&&r.seed===20106));
  if(!group.every(Boolean))return;
  const [r16,r20,live]=group;
  assert(group.every(r=>r.first_state===live.first_state&&r.first_wrist_crop===live.first_wrist_crop));
  assert(group.every(r=>r.contact_ok&&r.fault_id===61&&r.first_step===135));
  assert([r16,r20].every(r=>r.first_choice==="carry"&&r.score===9&&r.fault_endpoint==="outside"&&r.outside===1));
  assert(live.contained_success&&live.fault_endpoint==="source"&&live.original_delivered===0&&live.same_ids_regrasped);
  assert.deepEqual(live.actions,["D","return","D","return","B","carry","A","carry"]);
  assert.deepEqual(r16.edge_rows,[90,90,90,90,90]);
  assert.deepEqual(r16.edge_rows,r20.edge_rows);
  heading("SEED 20106    /    OFF-CENTER TILT    /    LIVE MUJOCO",
    "Skydive fills the target without a spill",
    "At step 135, all three runs have the same physics state and identical wrist crop. V1 accepts a load of five.");
  const cards=[
    [live,"decision-02-wrist.jpg","The initial grasp","Five identical readings","The strips hit the table at row 90.","Both rules measure a 0 px gap.",yellow],
    [r20,"final-front.jpg","Both rules carry","9 / 10     ·     1 outside","Cookie 61 ends outside both trays.","The image shows the 20 px run.",red],
    [live,"final-front.jpg","Skydive returns twice","10 / 10     ·     0 outside","Cookie 61 stays in the source tray.","Columns B and A fill the target.",green],
  ];
  for(const [i,[run,file,label,metric,desc,note,color]] of cards.entries()){
    const x=64+605*i;
    box(x,268,582,636,card,18);
    text(label,x+291,327,36,white,600,"center","Arial",550);
    const image=await loadImage(join(dir,"..",run.run,file));
    const off=i===0?64:0,side=256-2*off;
    const left=x+111,top=357;
    g.save();g.beginPath();g.roundRect(left,top,360,360,12);g.clip();
    g.drawImage(image,off,off,side,side,left,top,360,360);
    if(i===0){
      for(const x0 of [107,117,128,138,148]){
        const a=left+(x0-off+.5)*360/side,b=top+(90-off+.5)*360/side;
        box(a-11,b-4,22,8,bg,4);box(a-9,b-2,18,4,yellow,2);
      }
    }
    g.restore();
    text(metric,x+291,776,35,color,700,"center","Arial",552);
    text(desc,x+291,830,28,white,500,"center","Arial",555);
    text(note,x+291,871,27,muted,400,"center","Arial",555);
  }
  text("Skydive rejected the same five cookies twice, then selected another group under the retry policy.",64,977,34,white,600);
  text("Original camera frames with scan markers added for replay. The recovery used 788 control steps. Each rule used 530.",64,1033,27,muted,400);
  save("recovery-20106");
}
async function equalGap(){
  const pair=[20102,20104].map(s=>runs.find(r=>r.seed===s&&r.method==="skydive"));
  if(!pair.every(Boolean))return;
  heading("EXPLORATORY    /    TWO DIFFERENT LIVE OBSERVATIONS",
    "One 19 px reading, two different decisions",
    "The edge gap alone cannot distinguish these two grasps. Both held five cookies in column C.");
  for(const [i,run] of pair.entries()){
    const a=run.attempts[i+1],x=64+i*908;
    assert.equal(a.edge_delta_px,19);
    assert.equal(a.column,"C");
    assert.equal(a.raised_ids.length,5);
    assert.equal(a.rule16,"return");
    assert.equal(a.rule20,"carry");
    assert.equal(a.choice,i?"carry":"return");
    assert.equal(a.executed_phase,i?"move_to_slot":"return_high");
    box(x,270,884,594,card,18);
    mono("SEED "+run.seed+"   /   STEP "+a.step+"   /   "+(i?"NEXT COLUMN":"REGRASP"),x+32,326,green,"left",22);
    text(i?"A nearly upright group":"A visibly tilted cookie",x+32,394,44,white,600,"left","Arial",805);
    const image=await loadImage(join(dir,"..",run.run,"decision-"+String(a.ticket).padStart(2,"0")+"-wrist.jpg"));
    g.save();g.beginPath();g.roundRect(x+32,435,382,382,10);g.clip();
    g.drawImage(image,64,64,128,128,x+32,435,382,382);
    g.restore();
    mono("DETECTED ROWS",x+450,464);
    text(a.rgb_edges.join("  "),x+450,509,28,white,600,"left","Menlo",418);
    mono("MAXIMUM TILT",x+450,579);
    text(a.max_tilt_deg.toFixed(2)+"°",x+450,637,50,white,600);
    box(x+450,675,398,2,line);
    mono("SKYDIVE ACTION",x+450,733);
    text(i?"Carry to target":"Return to source",x+450,793,40,i?green:yellow,700,"left","Arial",407);
  }
  text("On both wrist images, the 16 px rule votes Return and the 20 px rule votes Carry.",64,939,35,white,600);
  text("The two histories differ. Rule votes were recomputed from the saved frames. Tilt comes from the simulator audit.",64,996,27,muted,400);
  text("Skydive saw camera images without tilt labels. These observations are part of the original trials.",64,1040,27,muted,400);
  save("equal-gap");
}
if(counts)summary();
evidence().then(recovery).then(equalGap).catch(e=>{console.error(e);process.exitCode=1});

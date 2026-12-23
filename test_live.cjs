const rank=require('./docs/live.js'),d=require('./docs/live.json'),ref=require('./gallery.json');
const assert=require('node:assert/strict');
assert.deepEqual(d.images,ref.images);
for(const k of ['raw','topology']){
  assert.deepEqual(d.images.map(a=>rank(a,d,k)[0].i),ref[k]);
  console.log(k,'400/400 predictions match Python');
}

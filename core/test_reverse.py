from usf08 import Field
from usf10_core import reverse_update
from common import np
shape=(5,5,5); z=np.indices(shape)[2]; phi=(2.5-z)*.01; w=np.ones(shape,dtype='f4')*4; w[0]=0
f=Field(np.zeros(3),.01,phi.astype('f4'),w,np.zeros(shape,'u4'),np.ones(shape,'u4'),np.ones(shape,'u2'))
O=np.array([[.025,.025,0.]]); D=np.array([[0.,0.,1.]]); r=np.array([.03]); q=np.ones(1)
g,rec=reverse_update(f,{'M':(O,D,r,q),'N':(O,D,r,q)},.02)
assert len(rec['M']['index']) and len(rec['N']['index']); assert np.max(g.weight-f.weight)<=1.00001
assert np.array_equal(g.views,f.views) and np.array_equal(g.free,f.free) and np.array_equal(g.hits,f.hits)
assert np.array_equal(g.tsdf[w==0],f.tsdf[w==0]) and np.array_equal(g.weight[w==0],f.weight[w==0])
print('REVERSE M/N PASS',len(rec['M']['index']),len(rec['N']['index']))

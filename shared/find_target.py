import drone_slam as ds
client, sim = ds.connect()
for h in sim.getObjectsInTree(sim.handle_scene):
    a = sim.getObjectAlias(h, -1)
    if 'target' in a.lower() or a.lower().startswith(('drone', 'scout', 'quad')):
        p = sim.getObjectParent(h)
        pa = sim.getObjectAlias(p, -1) if p != -1 else '(none, top level)'
        print('%-22s parent=%-22s path=%s' % (a, pa, sim.getObjectAlias(h, 2)))
from migrate import migrate
assert migrate({'schema':1,'projects':[{'id':'a','root':'/a','enabled':True}]}) == {'schema':2,'projects':[{'id':'a','workspace':'/a','enabled':True}]}
assert migrate({'schema':1,'projects':[]}) == {'schema':2,'projects':[]}
print('visible checks passed')

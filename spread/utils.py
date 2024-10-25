
#   ____             _ _                                
#  |_  /___ _ _ _ _ (_) |_____   _ _  __ _ _ __  ___ ___
#   / // -_) '_| ' \| | / / -_) | ' \/ _` | '  \/ -_|_-<
#  /___\___|_| |_||_|_|_\_\___| |_||_\__,_|_|_|_\___/__/
                                                      



names = ['Piston','Tilt-X','Tilt-Y',
'Defocus','Astigmatism X','Astigmatism Y',
'Coma X','Coma Y','Trefoil X','Trefoil Y',
'Primary Spherical','Secondary Astigmatism X','Secondary Astigmatism Y','Tetrafoil X','Tetrafoil Y',
'Secondary Coma X','Secondary Coma Y',
'Secondary Trefoil X','Secondary Trefoil Y','Pentafoil X','Pentafoil Y',
'Secondary Spherical','Tertiary Coma X','Tertiary Coma Y','Tertiary Astigmatism X','Tertiary Astigmatism Y',
'Hexafoil X','Hexafoil Y','Quaternary Coma X','Quaternary Coma Y',
'Quaternary Astigmatism X','Quaternary Astigmatism Y','Tertiary Trefoil X','Tertiary Trefoil Y','Heptafoil X','Heptafoil Y']

# with open('../data/names_polynomials.txt') as f:
#     names = f.readlines()
Optical_aberration_names = [x.strip() for x in names]
Optical_aberration_names
Aberrations_abbreviations = [('Vertical','V.'),('Horizontal','H.'),('Oblique','Ob.'),
                         ('Primary','1st'),('Secondary','2nd'),('Tertiary','3rd'),('Quaternary','4th'),
                         ('Astigmatism','Astig.'),('Coma','Coma'),
                         ('Trefoil','Trefoil'),
                        #  ('Spherical','Sph.'),
                         ('Quadrafoil','Quadrafoil')]

Optical_aberration_names_short = []
for name in Optical_aberration_names:
    for old,new in Aberrations_abbreviations:
        name = name.replace(old,new)
    Optical_aberration_names_short.append(name)
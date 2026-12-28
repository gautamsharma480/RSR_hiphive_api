# 1. Define a hexagonal lattice (a and c in Angstroms)

import numpy as np
from ase.lattice import HEX
import matplotlib.pyplot as plt

# 1. Create hexagonal lattice and bandpath
lat = HEX(a=3.2386204789441, c=5.2769599674312)
bp = lat.bandpath()

# Turn off default reciprocal lattice vectors (b1, b2, b3) to draw clean kx, ky, kz axes
ax = bp.plot(vectors=False,  show=False)

# 2. Make Brillouin zone edges thin (not bold)
for line in ax.lines:
    # Keep the red k-path slightly thicker than the black BZ frame, or set all to 0.8
    if line.get_color() in ["k", "black", (0, 0, 0, 1)]:
        line.set_linewidth(1.8)   # Thin BZ cell edges
    else:
        line.set_linewidth(1.5)   # Highlighted k-path lines

# 3. Increase font size of high-symmetry points (Γ, M, K, A, L, H)
for txt in ax.texts:
    txt.set_fontsize(11)
    txt.set_fontweight("normal")  # Use "bold" if you want only labels bold

# 4. Add custom kx, ky, kz arrows originating from Γ (0, 0, 0)
axis_len = 1.0  # Adjust length to extend slightly outside the hexagon
arrow_kwargs = dict(color="dimgray", linewidth=1.2, arrow_length_ratio=0.12)

ax.quiver(0, 0, 0, axis_len, 0, 0, **arrow_kwargs)
ax.quiver(0, 0, 0, 0, axis_len, 0, **arrow_kwargs)
ax.quiver(0, 0, 0, 0, 0, axis_len, **arrow_kwargs)

# Label kx, ky, kz at the tips of the arrows
label_offset = 1.08
ax.text(axis_len * label_offset, 0, 0, r"$k_x$", fontsize=11, color="black")
ax.text(0, axis_len * label_offset, 0, r"$k_y$", fontsize=11, color="black")
ax.text(0, 0, axis_len * label_offset, r"$k_z$", fontsize=11, color="black")

# 5. Adjust figure size, camera angle, and export
ax.figure.set_size_inches(4.5, 4.5)
ax.view_init(elev=22, azim=35)

plt.savefig("hexagonal_bz_custom.png", dpi=600, bbox_inches="tight", transparent=True)
#plt.savefig("hexagonal_bz_custom.svg", bbox_inches="tight")
plt.show()


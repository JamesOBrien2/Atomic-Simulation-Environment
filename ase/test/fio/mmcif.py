import os
import tempfile

import numpy as np

from ase.io import read
from ase.io.formats import filetype


mmcif_content = """
data_models
_cell.length_a 10.0
_cell.length_b 11.0
_cell.length_c 12.0
_cell.angle_alpha 90
_cell.angle_beta 90
_cell.angle_gamma 90
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 C C1 LBL A1 1 AUTH_C1 AUTHRES AUTHCHAIN 101 0.0 0.0 0.0 1.00 10.0 1
ATOM 2 O O2 LBL A1 2 ? ? ? ? 1.0 0.0 0.0 ? . 1
ATOM 3 N N3 LBL B2 3 AUTH_N3 AUTHRES2 AUTHCHAIN2 202 0.0 1.0 0.0 . 12.5 2
ATOM 4 H H4 LBL B2 4 ? ? ? ? 1.0 1.0 0.0 0.50 8.0 2
"""


classic_cif_content = """
data_cif
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na 0.0 0.0 0.0
Cl 0.5 0.5 0.5
"""


def _write_tmpfile(suffix, content):
    fd, filename = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, 'w') as handle:
        handle.write(content)
    return filename


def test_mmcif_read_and_arrays():
    filename = _write_tmpfile('.mmcif', mmcif_content)
    pdbx_filename = _write_tmpfile('.pdbx', mmcif_content)
    try:
        assert filetype(filename) == 'mmcif'
        assert filetype(pdbx_filename) == 'mmcif'

        images = read(filename, format='mmcif', index=':')
        assert len(images) == 2

        first = read(filename, format='mmcif', index=0)
        assert len(first) == 2
        assert np.allclose(first.get_cell_lengths_and_angles()[:3],
                           [10.0, 11.0, 12.0])
        assert first.get_pbc().all()
        assert np.allclose(first.positions[0], [0.0, 0.0, 0.0])
        assert np.allclose(first.positions[1], [1.0, 0.0, 0.0])

        assert np.allclose(first.arrays['occupancy'], [1.0, 1.0])
        assert np.allclose(first.arrays['bfactor'], [10.0, 0.0])
        assert list(first.arrays['atomtypes']) == ['AUTH_C1', 'O2']
        assert list(first.arrays['residuenames']) == ['AUTHRES', 'LBL']
        assert list(first.arrays['residuenumbers']) == [101, 2]
        assert list(first.arrays['chainids']) == ['AUTHCHAIN', 'A1']

        last = read(filename, format='mmcif')
        assert len(last) == 2
        assert np.allclose(last.positions[0], [0.0, 1.0, 0.0])
        assert np.allclose(last.arrays['occupancy'], [1.0, 0.5])
        assert np.allclose(last.arrays['bfactor'], [12.5, 8.0])
        assert list(last.arrays['atomtypes']) == ['AUTH_N3', 'H4']
        assert list(last.arrays['residuenumbers']) == [202, 4]
        assert list(last.arrays['chainids']) == ['AUTHCHAIN2', 'B2']
    finally:
        os.unlink(filename)
        os.unlink(pdbx_filename)


def test_mmcif_autodetect_for_cif_extension():
    mmcif_filename = _write_tmpfile('.cif', mmcif_content)
    cif_filename = _write_tmpfile('.cif', classic_cif_content)
    try:
        assert filetype(mmcif_filename) == 'mmcif'
        assert filetype(cif_filename) == 'cif'

        atoms = read(mmcif_filename)
        assert len(atoms) == 2
        assert 'chainids' in atoms.arrays

        forced_cif = read(mmcif_filename, format='cif')
        assert len(forced_cif) == 2
        assert 'chainids' in forced_cif.arrays
    finally:
        os.unlink(mmcif_filename)
        os.unlink(cif_filename)

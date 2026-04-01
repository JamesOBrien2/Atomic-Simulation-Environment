"""Read structures from mmCIF / PDBx files."""

import re
import warnings

import numpy as np

from ase import Atoms
from ase.geometry import cellpar_to_cell
from ase.io.cif import parse_cif, tags2atoms
from ase.utils import basestring


def _is_missing(value):
    return (value is None or
            (isinstance(value, basestring) and value.strip() in ['.', '?']))


def _get_atom_site_length(tags):
    keys = ['_atom_site.cartn_x', '_atom_site.fract_x',
            '_atom_site.type_symbol', '_atom_site.label_atom_id',
            '_atom_site.label']
    for key in keys:
        values = tags.get(key)
        if isinstance(values, list):
            return len(values)
    return None


def _split_model_indices(tags, natoms):
    values = tags.get('_atom_site.pdbx_pdb_model_num')
    if not isinstance(values, list) or len(values) != natoms:
        return [list(range(natoms))]

    model2indices = {}
    model_order = []
    for i, value in enumerate(values):
        if _is_missing(value):
            value = 1
        if value not in model2indices:
            model2indices[value] = []
            model_order.append(value)
        model2indices[value].append(i)
    return [model2indices[value] for value in model_order]


def _select_model_tags(tags, atom_indices, natoms):
    model_tags = {}
    for key, values in tags.items():
        if (key.startswith('_atom_site') and isinstance(values, list) and
                len(values) == natoms):
            model_tags[key] = [values[i] for i in atom_indices]
        else:
            model_tags[key] = values
    return model_tags


def _normalize_mmcif_tags(tags):
    normalized = tags.copy()

    keymap = {
        '_cell.length_a': '_cell_length_a',
        '_cell.length_b': '_cell_length_b',
        '_cell.length_c': '_cell_length_c',
        '_cell.angle_alpha': '_cell_angle_alpha',
        '_cell.angle_beta': '_cell_angle_beta',
        '_cell.angle_gamma': '_cell_angle_gamma',
        '_space_group.name_h-m_alt': '_space_group_name_h-m_alt',
        '_atom_site.type_symbol': '_atom_site_type_symbol',
        '_atom_site.label': '_atom_site_label',
        '_atom_site.label_atom_id': '_atom_site_label',
        '_atom_site.cartn_x': '_atom_site_cartn_x',
        '_atom_site.cartn_y': '_atom_site_cartn_y',
        '_atom_site.cartn_z': '_atom_site_cartn_z',
        '_atom_site.fract_x': '_atom_site_fract_x',
        '_atom_site.fract_y': '_atom_site_fract_y',
        '_atom_site.fract_z': '_atom_site_fract_z',
        '_atom_site.occupancy': '_atom_site_occupancy',
    }

    for source, target in keymap.items():
        if source in normalized and target not in normalized:
            normalized[target] = normalized[source]
    return normalized


def _set_array(atoms, name, values):
    if values is None:
        return
    if len(values) != len(atoms):
        warnings.warn('Length of {} array, {}, different from number of '
                      'atoms {}'.format(name, len(values), len(atoms)))
        return
    atoms.set_array(name, np.array(values))


def _pick_tag(tags, auth_key, label_key, natoms, default):
    auth_values = tags.get(auth_key)
    label_values = tags.get(label_key)
    if not isinstance(auth_values, list):
        auth_values = None
    if not isinstance(label_values, list):
        label_values = None
    if auth_values is None and label_values is None:
        return None

    values = []
    for i in range(natoms):
        value = None
        if auth_values is not None and i < len(auth_values):
            value = auth_values[i]
        if _is_missing(value):
            value = None
        if value is None and label_values is not None and i < len(label_values):
            value = label_values[i]
            if _is_missing(value):
                value = None
        if value is None:
            value = default
        values.append(value)
    return values


def _to_float(values, default):
    converted = []
    for value in values:
        if _is_missing(value):
            converted.append(default)
        else:
            try:
                converted.append(float(value))
            except (TypeError, ValueError):
                converted.append(default)
    return converted


def _to_int(values, default):
    converted = []
    for value in values:
        if _is_missing(value):
            converted.append(default)
        else:
            try:
                converted.append(int(value))
            except (TypeError, ValueError):
                try:
                    converted.append(int(float(value)))
                except (TypeError, ValueError):
                    converted.append(default)
    return converted


def _to_string(values, default):
    converted = []
    for value in values:
        if _is_missing(value):
            converted.append(default)
        else:
            converted.append(str(value))
    return converted


def _pad_values(values, natoms, default):
    padded = []
    for i in range(natoms):
        if i < len(values):
            padded.append(values[i])
        else:
            padded.append(default)
    return padded


def _add_biomolecular_arrays(atoms, tags):
    natoms = len(atoms)

    occupancy = tags.get('_atom_site.occupancy')
    if isinstance(occupancy, list):
        values = _pad_values(occupancy, natoms, 1.0)
        _set_array(atoms, 'occupancy', _to_float(values, 1.0))

    bfactor = tags.get('_atom_site.b_iso_or_equiv')
    if isinstance(bfactor, list):
        values = _pad_values(bfactor, natoms, 0.0)
        _set_array(atoms, 'bfactor', _to_float(values, 0.0))

    atomtypes = _pick_tag(tags, '_atom_site.auth_atom_id',
                          '_atom_site.label_atom_id', natoms, '')
    _set_array(atoms, 'atomtypes', _to_string(atomtypes, ''))

    residuenames = _pick_tag(tags, '_atom_site.auth_comp_id',
                             '_atom_site.label_comp_id', natoms, '')
    _set_array(atoms, 'residuenames', _to_string(residuenames, ''))

    residuenumbers = _pick_tag(tags, '_atom_site.auth_seq_id',
                               '_atom_site.label_seq_id', natoms, 0)
    _set_array(atoms, 'residuenumbers', _to_int(residuenumbers, 0))

    chainids = _pick_tag(tags, '_atom_site.auth_asym_id',
                         '_atom_site.label_asym_id', natoms, '')
    _set_array(atoms, 'chainids', _to_string(chainids, ''))


def _safe_float(values, index, default=0.0):
    if index >= len(values):
        return default
    value = values[index]
    if _is_missing(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _build_basic_atoms(tags):
    labels = tags.get('_atom_site_type_symbol')
    if not isinstance(labels, list):
        labels = tags.get('_atom_site_label')
    if not isinstance(labels, list):
        raise KeyError('No atom labels in mmCIF block')

    symbols = []
    for label in labels:
        if _is_missing(label):
            raise RuntimeError('Missing element label in mmCIF block')
        match = re.search(r'([A-Z][a-z]?)', str(label))
        if match is None:
            raise RuntimeError('Could not determine chemical symbol')
        symbols.append(match.group(0))

    n = len(symbols)
    cell_keys = ['_cell_length_a', '_cell_length_b', '_cell_length_c',
                 '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma']
    if all(key in tags and not _is_missing(tags[key]) for key in cell_keys):
        cellpar = [float(tags[key]) for key in cell_keys]
        cell = cellpar_to_cell(cellpar)
        pbc = True
    else:
        cell = None
        pbc = False

    has_cartn = all(isinstance(tags.get(key), list)
                    for key in ['_atom_site_cartn_x',
                                '_atom_site_cartn_y',
                                '_atom_site_cartn_z'])
    has_fract = all(isinstance(tags.get(key), list)
                    for key in ['_atom_site_fract_x',
                                '_atom_site_fract_y',
                                '_atom_site_fract_z'])

    if has_cartn:
        x = tags['_atom_site_cartn_x']
        y = tags['_atom_site_cartn_y']
        z = tags['_atom_site_cartn_z']
        positions = [[_safe_float(x, i), _safe_float(y, i), _safe_float(z, i)]
                     for i in range(n)]
        return Atoms(symbols=symbols, positions=positions,
                     cell=cell, pbc=pbc)

    if has_fract:
        if cell is None:
            raise RuntimeError('Fractional coordinates without unit cell')
        x = tags['_atom_site_fract_x']
        y = tags['_atom_site_fract_y']
        z = tags['_atom_site_fract_z']
        scaled_positions = [[_safe_float(x, i), _safe_float(y, i),
                             _safe_float(z, i)] for i in range(n)]
        return Atoms(symbols=symbols, scaled_positions=scaled_positions,
                     cell=cell, pbc=True)

    raise RuntimeError('No coordinates found in mmCIF block')


def read_mmcif(fileobj, index=-1, read_arrays=True, store_tags=False,
               fractional_occupancies=True):
    """Read mmCIF / PDBx files."""
    if isinstance(fileobj, basestring):
        fileobj = open(fileobj)

    images = []
    for blockname, tags in parse_cif(fileobj):
        natoms = _get_atom_site_length(tags)
        if natoms is None or natoms == 0:
            continue

        for atom_indices in _split_model_indices(tags, natoms):
            model_tags = _select_model_tags(tags, atom_indices, natoms)
            normalized_tags = _normalize_mmcif_tags(model_tags)
            try:
                atoms = tags2atoms(normalized_tags, store_tags=False,
                                   fractional_occupancies=fractional_occupancies)
            except (AttributeError, KeyError, RuntimeError, ValueError):
                try:
                    atoms = _build_basic_atoms(normalized_tags)
                except (KeyError, RuntimeError, ValueError):
                    continue

            if store_tags:
                atoms.info.update(normalized_tags.copy())
            if read_arrays:
                _add_biomolecular_arrays(atoms, model_tags)
            images.append(atoms)

    return images[index]

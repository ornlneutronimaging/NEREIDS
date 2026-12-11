//! Element names and symbols indexed by atomic number.

/// Return the element symbol for atomic number Z.
///
/// Zero denotes a neutron. Values above 118 have no symbol.
pub fn element_symbol(z: u32) -> Option<&'static str> {
    ELEMENT_SYMBOLS.get(z as usize).copied()
}

/// Return the element name for atomic number Z.
///
/// Zero denotes a neutron. Values above 118 have no name.
pub fn element_name(z: u32) -> Option<&'static str> {
    ELEMENT_NAMES.get(z as usize).copied()
}

/// Return the atomic number for an element symbol.
///
/// Element symbols are case-insensitive except for N (nitrogen) and n (neutron).
pub fn symbol_to_z(symbol: &str) -> Option<u32> {
    if symbol == "n" {
        return Some(0);
    }
    let lower = symbol.to_lowercase();
    for (z, &sym) in ELEMENT_SYMBOLS.iter().enumerate().skip(1) {
        if sym.to_lowercase() == lower {
            return Some(z as u32);
        }
    }
    None
}

#[rustfmt::skip]
static ELEMENT_SYMBOLS: &[&str] = &[
    "n",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",
    "Ne", "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",
    "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
    "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr",
    "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm",
    "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au",
    "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac",
    "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es",
    "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt",
    "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

#[rustfmt::skip]
static ELEMENT_NAMES: &[&str] = &[
    "neutron",     "Hydrogen",    "Helium",      "Lithium",     "Beryllium",
    "Boron",       "Carbon",      "Nitrogen",    "Oxygen",      "Fluorine",
    "Neon",        "Sodium",      "Magnesium",   "Aluminum",    "Silicon",
    "Phosphorus",  "Sulfur",      "Chlorine",    "Argon",       "Potassium",
    "Calcium",     "Scandium",    "Titanium",    "Vanadium",    "Chromium",
    "Manganese",   "Iron",        "Cobalt",      "Nickel",      "Copper",
    "Zinc",        "Gallium",     "Germanium",   "Arsenic",     "Selenium",
    "Bromine",     "Krypton",     "Rubidium",    "Strontium",   "Yttrium",
    "Zirconium",   "Niobium",     "Molybdenum",  "Technetium",  "Ruthenium",
    "Rhodium",     "Palladium",   "Silver",      "Cadmium",     "Indium",
    "Tin",         "Antimony",    "Tellurium",   "Iodine",      "Xenon",
    "Cesium",      "Barium",      "Lanthanum",   "Cerium",      "Praseodymium",
    "Neodymium",   "Promethium",  "Samarium",    "Europium",    "Gadolinium",
    "Terbium",     "Dysprosium",  "Holmium",     "Erbium",      "Thulium",
    "Ytterbium",   "Lutetium",    "Hafnium",     "Tantalum",    "Tungsten",
    "Rhenium",     "Osmium",      "Iridium",     "Platinum",    "Gold",
    "Mercury",     "Thallium",    "Lead",        "Bismuth",     "Polonium",
    "Astatine",    "Radon",       "Francium",    "Radium",      "Actinium",
    "Thorium",     "Protactinium","Uranium",     "Neptunium",   "Plutonium",
    "Americium",   "Curium",      "Berkelium",   "Californium", "Einsteinium",
    "Fermium",     "Mendelevium", "Nobelium",    "Lawrencium",  "Rutherfordium",
    "Dubnium",     "Seaborgium",  "Bohrium",     "Hassium",     "Meitnerium",
    "Darmstadtium","Roentgenium", "Copernicium", "Nihonium",    "Flerovium",
    "Moscovium",   "Livermorium", "Tennessine",  "Oganesson",
];

#[cfg(test)]
mod tests;

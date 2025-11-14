"""
SMARTS паттерны для классификации функциональных групп и колебаний
"""

from rdkit import Chem
from rdkit import RDLogger

# Отключение предупреждений RDKit
RDLogger.DisableLog('rdApp.*')


# SMARTS паттерны для 17 классов функциональных групп
FUNC_GROUP_SMARTS_17 = {
    'alkane': '[CX4;H0,H1,H2,H4]',
    'methyl': '[CH3]',
    'alkene': '[CX3]=[CX3]',
    'alkyne': '[CX2]#C',
    'alcohols': '[#6][OX2H]',
    'amines': '[NX3;H2,H1;!$(NC=O)]',
    'nitriles': '[NX1]#[CX2]',
    'aromatics': '[$([cX3](:*):*),$([cX2+](:*):*)]',
    'alkyl halides': '[#6][F,Cl,Br,I]',
    'esters': '[#6][CX3](=O)[OX2H0][#6]',
    'ketones': '[#6][CX3](=O)[#6]',
    'aldehydes': '[CX3H1](=O)[#6]',
    'carboxylic acids': '[CX3](=O)[OX2H1]',
    'ether': '[OD2]([#6])[#6]',
    'acyl halides': '[CX3](=[OX1])[F,Cl,Br,I]',
    'amides': '[NX3][CX3](=[OX1])[#6]',
    'nitro': '[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]'
}


# SMARTS паттерны для 72 классов колебаний (сокращенный словарь)
BONDS_TYPES_SMARTS_72 = {
    'C─H alkyl methyl 1260 strong/1380 weak/2870 medium to strong/2960 medium to strong': '[CH3]',
    'C─H alkyl methylene 1470 strong/2850 medium to strong/2925 medium to strong': '[CX4;H2]',
    'C─H alkyl methine 2890 weak': '[CX4;H1]',
    'C─H vinyl C═CH2 900 strong/2975 medium/3080 medium': '[CX3]=[CH2]',
    'C─H vinyl C═CH 3020 medium': '[CX3]=[CX3;H1]',
    'C─H vinyl monosubstituted alkenes 900 strong/990 strong': '[CX3;H2]=[CX3;H1]',
    'C─H vinyl cis-disubstituted alkenes 670–700 strong': '[!H]\\[CX3;H1]=[CX3;H1]/[!H]',
    'C─H vinyl trans-disubstituted alkenes 965 strong': '[!H]/[CX3;H1]=[CX3;H1]/[!H]',
    'C─H vinyl trisubstituted alkenes 800–840 strong to medium': '[CX3;H1]=[CX3;H0]',
    'C─H aromatic benzene/sub. benzene 3070 weak': '[c;H1]',
    'C─H aromatic monosubstituted benzene 700–750 strong': '[c;!H1]1[c;H1][c;H1][c;H1][c;H1][c;H1]1',
    'C─H aromatic monosubstituted benzene 690–710 strong': '[c;!H1]1[c;H1][c;H1][c;H1][c;H1][c;H1]1',
    'C─H aromatic ortho-disub. benzene 750 strong': '[c;!H1]1[c;H1][c;H1][c;H1][c;H1][c;!H1]1',
    'C─H aromatic meta-disub. benzene 750–800 strong': '[c;!H1]1[c;H1][c;H1][c;H1][c;!H1][c;H1]1',
    'C─H aromatic meta-disub. benzene 860–900 strong': '[c;!H1]1[c;H1][c;H1][c;H1][c;!H1][c;H1]1',
    'C─H aromatic para-disub. benzene 800–860 strong': '[c;!H1]1[c;H1][c;H1][c;!H1][c;H1][c;H1]1',
    'C─H alkynes any 3300 medium': '[CH1]#C',
    'C─H aldehydes any 2720 medium': '[CX3H1](=O)',
    'C─H aldehydes any 2820 medium': '[CX3H1](=O)',
    'C═C acyclic C═C monosub. alkenes 1645 medium': '[CX3;H1]=[CH2]',
    'C═C acyclic C═C 1,1-disub. alkenes 1655 medium': '[CX3;!H1,!H2]=[CH2]',
    'C═C acyclic C═C cis-1,2-disub. alkenes 1660 medium': '*\\[CX3;!H2,H1]=[CX3;!H2,H1]/*',
    'C═C acyclic C═C trans-1,2-disub. alkenes 1675 medium': '*\\[CX3;!H2,H1]=[CX3;!H2,H1]/*',
    'C═C acyclic C═C trisub., tetrasub. alkenes 1670 weak': ['[CX3]=[CX3;H0]', '[CX3;H0]=[CX3;H0]'],
    'C═C conjugated C═C dienes 1600 strong/1650 strong': '[CX3]=[CX3][CX3]=[CX3]',
    'C═C with benzene ring dienes 1625 strong': '[CX3]=[CX3][r6]',
    'C═C with C═O dienes 1600 strong': '[CX3]=[CX3][CX3]=[O]',
    'C═C C═C (both sp2) any 1640–1680 medium': '[CX3]=[CX3]',
    'C═C aromatic C═C any 1450/1500/1580/1600 weak to strong (usually 3 or 4)': 'cc',
    'C═C C≡C terminal alkynes 2100–2140 weak': '[CH1]#C',
    'C═C C≡C disubst. alkynes 2190–2260 very weak (often indistinguishable)': '[CD2]#[CD2]',
    'C=O aldehyde/ketone saturated aliph./cyclic 6-membered 1720 ': ['[#6][CX3](=O)[#6]', '[CX3H1](=O)[#6]', '[r6][CX3](=O)', '[r6][CX3H1](=O)'],
    'C=O aldehyde/ketone α,β-unsaturated 1685 ': ['[CX3]=[CX3][CX3](=O)[#6]', '[CX3]=[CX3][#6][CX3](=O)[#6]', '[CX3]=[CX3][CX3H1](=O)', '[CX3]=[CX3][#6][CX3H1](=O)'],
    'C=O aldehyde/ketone aromatic ketones 1685 ': 'c[CX3](=O)',
    'C=O aldehyde/ketone aldehydes 1725 influenced by conjugation (as with ketones)': '[#6][CX3H1](=O)',
    'C=O carboxylic acids/derivates saturated carboxylic acids 1710 ': '[!$(*#C),!$(*=C)][CX3](=O)[OX2H1]',
    'C=O carboxylic acids/derivates unsat./aromatic carb. acids 1680–1690 ': '[$(*#C),$(*=C),c][CX3](=O)[OX2H1]',
    'C=O carboxylic acids/derivates esters and lactones 1735 influenced by conjugation and ring size (as with ketones)': ['[#6][CX3](=O)[OX2H0][#6]', '[r][CX3](=O)[OX2H0]'],
    'C=O carboxylic acids/derivates anhydrides 1760 ': '[CX3](=O)[OX2H0][CX3](=O)',
    'C=O carboxylic acids/derivates anhydrides 1820 ': '[CX3](=O)[OX2H0][CX3](=O)',
    'C=O carboxylic acids/derivates acyl halides 1800 ': '[CX3](=[OX1])[F,Cl,Br,I]',
    'C=O carboxylic acids/derivates amides 1650 associated amides': '[NX3][CX3](=[OX1])[#6]',
    'C=O carboxylic acids/derivates amino acid zwitterions 1550–1610 ': ['[NH2][CX4][CX3](=O)[OX2H1]', '[NH3+][CX4][CX3](=O)[OX1-]'],
    'O─H alcohols, phenols low concentration 3610–3670/high concentration 3200–3400 broad': '[r6][OX2H1]',
    'O─H carboxylic acids low concentration 3500–3560/high concentration 3000 broad': '[CX3](=O)[OX2H1]',
    'N─H primary amines any 3400–3500 strong/1560–1640 strong': '[NX3H2]',
    'N─H secondary amines any > 3000 weak to medium': '[NX3H1]',
    'N─H ammonium ions any 2400–3200 multiple broad peaks': '[NH3+]',
    'C─O alcohols primary 1040–1060 strong, broad': '[CX4H2][OX2H1]',
    'C─O alcohols secondary ~ 1100 strong': '[CX4H1][OX2H1]',
    'C─O alcohols tertiary 1150–1200 medium': '[CX4H0][OX2H1]',
    'C─O phenols any 1200': '[r6][OX2H1]',
    'C─O ethers aliphatic 1120': '[CX4][OX2H0][CX4]',
    'C─O ethers aromatic 1220–1260': '[c][OX2H0][c]',
    'C─O carboxylic acids any 1250–1300': '[CX3](=O)[OX2H1]',
    'C─O esters any 1100–1300 two bands (distinct from ketones, which do not possess a C─O bond)': '[#6][CX3](=O)[OX2H0][#6]',
    'C─N aliphatic amines any 1020–1220 often overlapped': '[C;!c][NX3]',
    'C─N C═N any 1615–1700 similar conjugation effects to C═O': '[C](=N)',
    'C─N C≡N (nitriles) unconjugated 2250 medium': '[C](#N)',
    'C─N C≡N (nitriles) conjugated 2230 medium': '[CX3]=[CX3][C](#N)',
    'C─N R─N─C (isocyanides) any 2165–2110': ['[C-]#[N+][*]', '[C]=[N][*]'],
    'C─N R─N═C═S (isothiocyanates) any 2140–1990': '[S]=[C]=[N][*]',
    'C─X fluoroalkanes ordinary 1000–1100': '[CX4](F)',
    'C─X fluoroalkanes trifluoromethyl 1100–1200 two strong, broad bands': '[CX4](F)(F)(F)',
    'C─X chloroalkanes any 540–760 weak to medium': '[CX4](Cl)',
    'C─X bromoalkanes any 500–600 medium to strong': '[CX4](Br)',
    'C─X iodoalkanes any 500 medium to strong': '[CX4](I)',
    'N─O nitro compounds aliphatic 1540 stronger/aliphatic 1380 weaker': ['[C][NX3+](=O)[OX1-]', '[C][NX3](=O)[OX1]'],
    'N─O nitro compounds aromatic 1520 lower/1350 lower if conjugated': ['[c][NX3+](=O)[OX1-]', '[c][NX3](=O)[OX1]'],
    'P─C Organophosphorus compound aromatic 1440-1460 medium': '[P][C]',
    'P─O phosphorus oxide bonded 1195-1250 strong': '[P][O][*]',
    'P─O phosphorus oxide free 1250-1300 strong': '[P][O]',
}


def identify_functional_groups_17(inchi):
    """
    Определение присутствия 17 функциональных групп в молекуле
    
    Args:
        inchi: InChI строка молекулы
        
    Returns:
        list: бинарный список присутствия функциональных групп (17 элементов)
             None если не удалось обработать молекулу
    """
    try:
        mol = Chem.MolFromInchi(inchi, treatWarningAsError=True)
        if mol is None:
            return None
            
        mol_func_grps = []
        func_grp_structs = {
            func_name: Chem.MolFromSmarts(func_smarts)
            for func_name, func_smarts in FUNC_GROUP_SMARTS_17.items()
        }
        
        for func_name, func_struct in func_grp_structs.items():
            struct_matches = mol.GetSubstructMatches(func_struct)
            contains_func_grp = int(len(struct_matches) > 0)
            mol_func_grps.append(contains_func_grp)
            
        return mol_func_grps
    except:
        return None


def identify_bond_types_72(inchi):
    """
    Определение присутствия 72 типов колебаний в молекуле
    
    Args:
        inchi: InChI строка молекулы
        
    Returns:
        list: бинарный список присутствия типов колебаний (72 элемента)
             None если не удалось обработать молекулу
    """
    try:
        mol = Chem.MolFromInchi(inchi, treatWarningAsError=True)
        if mol is None:
            return None
            
        mol_bond_types = []
        
        for bond_type, smarts_pattern in BONDS_TYPES_SMARTS_72.items():
            contains_bond_type = 0
            struct_matches_list = []
            
            if isinstance(smarts_pattern, list):
                # Если паттерн - список, проверяем каждый
                for pattern in smarts_pattern:
                    struct = Chem.MolFromSmarts(pattern)
                    if struct is not None:
                        struct_matches = mol.GetSubstructMatches(struct)
                        if len(struct_matches) > 0:
                            struct_matches_list.append(struct_matches)
            else:
                # Одиночный паттерн
                struct = Chem.MolFromSmarts(smarts_pattern)
                if struct is not None:
                    struct_matches = mol.GetSubstructMatches(struct)
                    struct_matches_list = struct_matches
                    
            contains_bond_type = int(len(struct_matches_list) > 0)
            mol_bond_types.append(contains_bond_type)
            
        return mol_bond_types
    except:
        return None


# Некоррелированные классы будут добавлены после анализа корреляций
# Используйте скрипт analyze_correlations.py для генерации этого словаря
BONDS_TYPES_SMARTS_72_UNCORRELATED = None  # Будет загружен динамически при необходимости


def load_uncorrelated_classes(correlation_analysis_dir='data/correlation_analysis', threshold=0.8):
    """
    Загрузка некоррелированных классов из файла анализа корреляций
    
    Args:
        correlation_analysis_dir: директория с результатами анализа корреляций
        threshold: порог корреляции, использованный при анализе
        
    Returns:
        dict: словарь некоррелированных классов или None если файл не найден
    """
    import os
    from pathlib import Path
    
    project_root = Path(__file__).parent.parent.parent
    if not os.path.isabs(correlation_analysis_dir):
        correlation_analysis_dir = os.path.join(project_root, correlation_analysis_dir)
    
    dict_path = os.path.join(correlation_analysis_dir, f'uncorrelated_classes_dict_threshold_{threshold}.py')
    
    if os.path.exists(dict_path):
        # Динамическая загрузка словаря
        import importlib.util
        spec = importlib.util.spec_from_file_location("uncorrelated_classes", dict_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.BONDS_TYPES_SMARTS_72_UNCORRELATED
    else:
        print(f"Warning: Uncorrelated classes file not found at {dict_path}")
        print("Run analyze_correlations.py first to generate it.")
        return None


def identify_bond_types_uncorrelated(inchi, correlation_analysis_dir='data/correlation_analysis', threshold=0.8):
    """
    Определение присутствия некоррелированных типов колебаний в молекуле
    
    Args:
        inchi: InChI строка молекулы
        correlation_analysis_dir: директория с результатами анализа корреляций
        threshold: порог корреляции
        
    Returns:
        list: бинарный список присутствия типов колебаний (некоррелированные классы)
             None если не удалось обработать молекулу
    """
    uncorrelated_dict = load_uncorrelated_classes(correlation_analysis_dir, threshold)
    if uncorrelated_dict is None:
        return None
    
    try:
        mol = Chem.MolFromInchi(inchi, treatWarningAsError=True)
        if mol is None:
            return None
            
        mol_bond_types = []
        
        for bond_type, smarts_pattern in uncorrelated_dict.items():
            contains_bond_type = 0
            struct_matches_list = []
            
            if isinstance(smarts_pattern, list):
                # Если паттерн - список, проверяем каждый
                for pattern in smarts_pattern:
                    struct = Chem.MolFromSmarts(pattern)
                    if struct is not None:
                        struct_matches = mol.GetSubstructMatches(struct)
                        if len(struct_matches) > 0:
                            struct_matches_list.append(struct_matches)
            else:
                # Одиночный паттерн
                struct = Chem.MolFromSmarts(smarts_pattern)
                if struct is not None:
                    struct_matches = mol.GetSubstructMatches(struct)
                    struct_matches_list = struct_matches
                    
            contains_bond_type = int(len(struct_matches_list) > 0)
            mol_bond_types.append(contains_bond_type)
            
        return mol_bond_types
    except:
        return None


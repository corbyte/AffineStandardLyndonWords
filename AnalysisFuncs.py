from LyndonWords import *

def standard_delta_pattern(rootsys:rootSystem,index:int) -> bool:
    deltaWords = rootsys.get_chain(rootsys.delta)[index::rootsys.n]
    leftFac,rightFac = rootsys.standfac(deltaWords[0])
    for i in deltaWords[1:]:
        if(word.letter_list_cmp(i[:len(leftFac)],leftFac.string) != 0):
            return False
        parsed_form = rootsys.parse_to_block_format(i[len(leftFac):],include_flipped=False)
        if(len(parsed_form) != 2):
            return False
        if(word.letter_list_cmp(parsed_form[1].get_letter_arr(), rightFac.string) != 0):
            return False
        if(parsed_form[0].get_type() != 'im'):
            return False
    return True 

def flipped_delta_pattern(rootsys: rootSystem, index: int) ->bool:
    deltaWords = rootsys.get_chain(rootsys.delta)[index::rootsys.n]
    leftFac,rightFac = rootsys.standfac(deltaWords[0])
    for i in deltaWords[1:]:
        if(word.letter_list_cmp(i[:len(leftFac)],leftFac.string) != 0):
            return False
        parsed_form = rootsys.parse_to_block_format(i[len(leftFac):],True)
        if(len(parsed_form) != 2):
            return False
        if(word.letter_list_cmp(parsed_form[1].get_letter_arr(), rightFac.string) != 0):
            return False
        if(parsed_form[0].get_type() != 'pim'):
            return False
    return True 

def definitive_delta_pattern(rootsys: rootSystem, index: int)-> bool:
    deltaWords = rootsys.get_chain(rootsys.delta)[index::rootsys.n]
    leftFac,rightFac = rootsys.standfac(deltaWords[0])
    for i in deltaWords[1:]:
        if(word.letter_list_cmp(i[:len(leftFac)],leftFac.string) != 0):
            return False
        parsed_form = rootsys.parse_to_block_format(i[len(leftFac):],True)
        if(len(parsed_form) != 2):
            return False
        if(word.letter_list_cmp(parsed_form[1].get_letter_arr(), rightFac.string) != 0):
            return False
        if(parsed_form[0].get_type() != 'pim'):
            return False
    return True 
class deltaTypes:
    def __init__(self,index:int,hs:list,type:str,insertedIndex:int,leftfac:str,rightfac:str, flipIndex = 0):
        self.index = index
        self.hs = hs
        #is either "last" or "cofac" or "neither" if something goes horribly wrong
        self.type = type
        self.insertedIndex = insertedIndex
        self.leftfac = leftfac
        self.rightfac = rightfac
        self.flipIndex = flipIndex
    def to_list(self):
        return [self.index,self.type,self.insertedIndex,self.leftfac,self.rightfac,self.flipindex]
class deltaTypesCollection:
    def __init__(self,rootsys:rootSystem,deltaTypesList):
        self.type = rootsys.type
        self.ordering = str(rootsys.ordering)
        self.deltaTypes = deltaTypesList
    def to_csv(self)->str:
        retstr = f"{self.type},{self.ordering},,,,,\n"
        for i in self.deltaTypes:
            retstr+= f"{i.index},{i.type},{i.insertedIndex},{i.leftfac},{i.rightfac},{i.flipIndex},[{' '.join([str(j) for j in i.hs])}]\n"
        return retstr
    def not_all_standard(self) -> bool:
        for i in self.deltaTypes:
            if i.type != "last":
                return True
        return False
def generate_delta_types(rootsys:rootSystem,k=2) ->deltaTypesCollection:
    deltaWords = rootsys.SL(rootsys.delta)
    listOfDeltaTypes = []
    kdeltaWords = rootsys.SL(rootsys.delta*k)
    for i in range(rootsys.n):
        kdeltaWord = kdeltaWords[i]
        if(standard_delta_pattern(rootsys,i)):
            breakType = "standard"
        elif(flipped_delta_pattern(rootsys,i)):
            breakType = "flipped"
        else:
            breakType = "other"
        factors = rootsys.standfac(deltaWords[i])
        block = rootsys.parse_to_block_format(kdeltaWord[-rootsys.deltaHeight - len(factors[1]):-len(factors[1])],True)[0]
        flip_index = block.get_perm_index()
        inserted_index = block.get_index()
        listOfDeltaTypes.append(deltaTypes(i+1,deltaWords[i].hs,breakType,inserted_index,factors[0].no_commas(),factors[1].no_commas(),flip_index))
    return deltaTypesCollection(rootsys,listOfDeltaTypes)
def costfac_delta_type_conditions_met(rootsys:rootSystem,deltaWords,index):
    factorization = rootsys.costfac(deltaWords[index])
    for i in range(index):
        if(factorization[1] < deltaWords[i]):
            if(rootsys.eBracket(rootsys.costfac(deltaWords[index])[1] + deltaWords[i])):
                return True
        else:
            break
    minusarr = np.zeros(rootsys.n+1,dtype=int)
    minusarr[deltaWords[index][-1].rootIndex] += 1
    if(word.letter_list_cmp(rootsys.SL(rootsys.delta - minusarr)[0].string,deltaWords[index][:-1]) != 0):
        return True
    for j in range(index):
        if(word.letter_list_cmp(rootsys.costfac(deltaWords[j])[0].string,
                        rootsys.costfac(deltaWords[index])[1].string[:-1]) == 0):
            return True
    return False
def last_split_delta_type_conditions_met(rootsys:rootSystem,deltaWords:list,index:int) -> bool:
    if(rootsys.delta[rootsys.ordering[0].rootIndex] == 1):
        return True
    rightfac = rootsys.costfac(deltaWords[index])[1]
    for deltaWord in deltaWords[:index]:
        if(word.letter_list_cmp(rootsys.costfac(deltaWord)[1].string,rightfac.string[:-1]) == 0):
            return True
    return False
def flipped_delta_type_conditions_met(rootsys:rootSystem,index:int) -> bool:
    SLi = rootsys.SL(rootsys.delta)[index]
    lastLetterIndex = SLi[-1].rootIndex
    SLprime = np.copy(rootsys.delta)
    SLprime[lastLetterIndex] -= 1
    if(word.letter_list_cmp(SLi[:-1],rootsys.SL(SLprime)[0].string)==0):
        return False
    leftfac,rightfac = rootsys.costfac(SLi)
    for i in range(len(rightfac)-1):
        if(leftfac[i] != rightfac[i]):
            return False
    return True
def check_delta_type_prediction(rootsys:rootSystem,k=2):
    #Depreciated
    result = generate_delta_types(rootsys,k)
    deltaWords = rootsys.SL(rootsys.delta)
    for i in range(len(result.deltaTypes)):
        if((result.deltaTypes[i].type == "cofac") != costfac_delta_type_conditions_met(rootsys,deltaWords,i)):
            yield (rootsys.type, str(rootsys.ordering),i+1,result.deltaTypes[i].type,"cofac")
        #if((result.deltaTypes[i].type == "last") != lastSplitDeltaTypeConditionsMet(rootsys,deltaWords,i)):
        #    exceptions.append((rootsys.type, str(rootsys.ordering),i+1,result.deltaTypes[i].type,"last"))
        if((result.deltaTypes[i].type == "flipped") != flipped_delta_type_conditions_met(rootsys,i)):
           yield (rootsys.type, str(rootsys.ordering),i+1,result.deltaTypes[i].type,"flipped") 
def check_delta_type_prediction_perms(rootsystems,k=2):
    rootsys:rootSystem
    for rootsys in rootsystems:
        for i in check_delta_type_prediction(rootsys,k):
            yield i
def check_standard_fac_same(rootsys:rootSystem,k=2):
    rootsys.generate_up_to_delta(k)
    baseFacs = [rootsys.standfac(i)[0] for i in rootsys.SL(rootsys.delta)]
    for i in range(len(baseFacs)):
        others = [rootsys.standfac(i)[0] for i in 
                  rootsys.get_chain(rootsys.delta)[i::len(baseFacs)]]
        for o in others:
            if(not np.all(o.degree-(o.height//(rootsys.deltaHeight))*rootsys.delta== baseFacs[i].degree)):
                return (str(rootsys.ordering),i,o.degree-(o.height//(rootsys.deltaHeight)),baseFacs[i].degree)
    return True
class MaxPeriodicityReturn:
    def __init__(self,periodicity,maxRoot,ordering):
        self.periodicity = periodicity
        self.maxRoot = maxRoot
        self.ordering = ordering
def max_periodicity_rootSystem(rootsys:rootSystem):
    max = 0
    for i in rootsys.baseRoots[:-1]:
        print(i)
        res = rootsys.periodicity(i)
        if(res > max):
            max = res
            maxRoot = i
    return MaxPeriodicityReturn(max,maxRoot,str(rootsys.ordering))
def check_basic_periodicity(rootSys:rootSystem,k=2):
    imwords = rootSys.SL(rootSys.delta)
    imfacs = [rootSys.costfac(i)[0] for i in imwords] + [rootSys.costfac(i)[1] for i in imwords]
    for i in rootSys.baseRoots:
        if(len(rootSys.SL(i+k*rootSys.delta)[0]) == 2):
            flag = False
            for imfac in imfacs:
                if(imfac == rootSys.SL(i)[0]):
                    flag = True
                    break
            if(not flag):
                return i
def verify_periodicity(rootSys:rootSystem):
    for _ in rootSys.verify_periodicity():
        return False
    return True
class lca_critical_roots_return_class:
    def __init__(self,rootsysorder,w,leftcrit,rightcrit):
        self.rootsysorder = rootsysorder
        self.word = w
        self.leftcrit = leftcrit
        self.rightcrit = rightcrit
    def __str__(self):
        return str((str(self.rootsysorder),self.word.no_commas(),self.leftcrit.no_commas(),self.rightcrit.no_commas()))
def lca_on_critical_roots(rootSys:rootSystem,k=5):
    for kdelta in range(k+1):
        for baseRoot in rootSys.baseRoots[:-1]:
            criticalPairs = list(rootSys.realized_critical_roots(kdelta *rootSys.delta + baseRoot))
            actual_word = rootSys.SL(kdelta * rootSys.delta + baseRoot)[0]
            for j in range(len(criticalPairs)):
                if(len(word.lca(actual_word,criticalPairs[j][0])) < len(criticalPairs[j][1])):
                    if(word.letter_list_cmp(actual_word.string,list(criticalPairs[j][0].string) + list(criticalPairs[j][1].string)) == 0):
                        continue
                    return lca_critical_roots_return_class(rootSys.ordering,actual_word,criticalPairs[j][0],criticalPairs[j][1])
    return None
def convexity_from_perm(rootsys:rootSystem,k=5,word_convexity=False):
    for i in rootsys.check_convexity(k,word_convexity):
        return (str(rootsys.ordering),i[0].no_commas(),i[1].no_commas(),i[2].no_commas())
    
def periodicity_ell_1(rootSys:rootSystem):
    left_parts = [rootSys.parse_to_block_format(i)[0] for i in rootSys.SL(3*rootSys.delta)]
    for i in rootSys.roots_with_periodicity_n(1):
        parse_block = rootSys.parse_to_block_format(rootSys.get_chain(i)[-1])
        if(len(parse_block) != 3):
            continue
        if parse_block[0].get_type() != 'word' or parse_block[0].get_type() != 'word':
            continue
        if parse_block[0] not in left_parts:
            return str(rootSys.ordering,i)
        return None
    
def check_irr_chains_conj(rootSys:rootSystem,k=3):
    irrchains = rootSys.irr_chains()
    for chain in irrchains:
        w = rootSys.SL(k*rootSys.delta + chain)[0]
        if(len(rootSys.to_chunk_format(w)) != 2):
            return (chain,str(rootSys.ordering))
    mod = 0
    for w in rootSys.get_chain(rootSys.delta,k)[rootSys.n:]:
        p = len(w) // rootSys.deltaHeight
        chain_word = rootSys.SL((p-1)*rootSys.delta + irrchains[mod])[0]
        if word.letter_list_cmp(chain_word.string,w.string) != -1:
            return (p,mod+1,w,str(rootSys.ordering))
        mod += 1
        mod %= rootSys.n
    return 
def dec_chunk_conj(rootSys):
    rootSys.generate_up_to_delta(rootSys.max_u_i())
    for dec_chain in rootSys.decreasing_chains():
        u = rootSys.u_i(dec_chain)
        s = rootSys.s(dec_chain)
        for i in range(1,s+1):
            if(count_chunks(rootSys, u + i*rootSys.delta) != i):
                return (str(rootSys.ordering),dec_chain,i)
    return None
    

def count_chunks(rootSys:rootSystem,root):
    word = rootSys.SL(root)[0]
    l = rootSys.to_chunk_format(word)
    s = 0
    for i in l:
        if type(i) is str:
            continue
        s += i[1]
    return s
def imaginary_left_stand_conj(rootSys:rootSystem):
    imwords = rootSys.SL(rootSys.delta)
    for i in range(len(imwords)):
        arr = np.zeros(rootSys.n,dtype=int)
        arr[i] = 1
        left_stand = rootSys.standfac(imwords[i])[0]
        new_basis = rootSys.old_to_new_basis(left_stand.degree)
        if(sum(new_basis) == 1):
            continue
        if not rootSys.contains_root(rootSys.new_to_old_basis(new_basis - arr)):
            return (rootSys,i)
    return None
def connectivity_conj(rootSys:rootSystem):
    rootSys.generate_up_to_delta(1)
    count = 0
    for i in rootSys.decreasing_chains():
        if rootSys.m_k(i) == rootSys.M_prime_k(i):
            count += 1
    if count > 1:
        return rootSys
    return None
def non_unique_splitting_conj(rootSys:rootSystem):
    imwords = rootSys.SL(rootSys.delta)
    for i in range(1,len(imwords)):
        if rootSys.costfac(imwords[i])[0] == rootSys.standfac(imwords[i])[0]:
            return rootSys
    return None
def ls_conj(rootSys:rootSystem):
    inc_roots = rootSys.increasing_chains()
    inc_roots.sort(key = lambda x: rootSys.SL(x)[0],reverse=True)
    imwords = rootSys.SL(rootSys.delta)
    im_left_stand = [rootSys.standfac(i)[0].degree for i in rootSys.SL(rootSys.delta)]
    j = 1
    for i in range(len(inc_roots)):
        if j == rootSys.n:
            break
        if np.all(inc_roots[i] == im_left_stand[j]):
            left = rootSys.standfac(rootSys.SL(inc_roots[i-1])[0])[0]
            if(word.letter_list_cmp(imwords[j].string,np.concatenate((left.string,rootSys.SL(rootSys.delta - left.degree)[0].string))) != 0):
                return (str(rootSys.ordering),j)
            j+=1
    return None
def rs_gt_conj(rootSys:rootSystem):
    inc_roots = rootSys.increasing_chains()
    inc_roots.sort(key = lambda x: rootSys.SL(x)[0],reverse=True)
    im_left_stand,im_right_stand = zip(*[rootSys.standfac(i) for i in rootSys.SL(rootSys.delta)])
    j = 1
    for i in range(len(inc_roots)):
        if j == rootSys.n:
            break
        if np.all(inc_roots[i] == im_left_stand[j].degree):
            right = im_right_stand[j]
            left_len = len(rootSys.standfac(rootSys.SL(inc_roots[i-1])[0])[0])
            left = im_left_stand[j][left_len:]
            if(word.letter_list_cmp(left,right) > 0):
                return (str(rootSys.ordering),j)
            j+=1
    return None
def rs_rs_conj(rootSys:rootSystem):
    inc_roots = rootSys.increasing_chains()
    inc_roots.sort(key = lambda x: rootSys.SL(x)[0],reverse=True)
    im_left_stand = [rootSys.standfac(i)[0].degree for i in rootSys.SL(rootSys.delta)]
    j = 1
    for i in range(len(inc_roots)):
        if j == rootSys.n:
            break
        if np.all(inc_roots[i] == im_left_stand[j]):
            rs1 = rootSys.standfac(rootSys.SL(inc_roots[i-1])[0])[1]
            rs2 = rootSys.SL(rootSys.delta - im_left_stand[j])[0]
            if( rs1 != rs2):
                return (str(rootSys.ordering),j)
            j+=1
    return None
def check_weakly_dec_conj(rootSys:rootSystem):
    if rootSys.delta[rootSys.ordering[0].rootIndex] == 1:
        return None
    inc_roots = rootSys.increasing_chains()
    inc_roots.sort(key = lambda x: rootSys.SL(x)[0],reverse=True)
    im_left_stand = [rootSys.standfac(i)[0].degree for i in rootSys.SL(rootSys.delta)]
    j = 1
    for i in range(len(inc_roots)):
        if np.all(inc_roots[i] == im_left_stand[j]):
            right = rootSys.SL(rootSys.delta - inc_roots[i-1])[0].degree
            if not rootSys.is_weakly_decreasing(right):
                return (str(rootSys.ordering),j)
            j+=1
        if j == rootSys.n:
            return None
def u_i_conj(rootSys:rootSystem):
    for i in rootSys.decreasing_chains():
        u = rootSys.u_i(i)
        for j in rootSys.get_decompositions(i + rootSys.delta,left_mono=-1,right_mono=-1):
            if(np.any(rootSys.u_i(j[0]) + rootSys.u_i(j[1]) != u)):
                return (str(rootSys.ordering),i)
def dec_split_conj(rootSys:rootSystem):
    for i in rootSys.decreasing_chains():
        u = rootSys.u_i(i)
        for j in range(1,rootSys.s(u)+1):
            (l,r) = rootSys.standfac(rootSys.SL(u + j* rootSys.delta)[0])
            if(rootSys.is_imaginary_height(len(l))):
                continue
            (lp,rp) = rootSys.standfac(rootSys.SL(u + (j+rootSys.s(u))*rootSys.delta)[0])
            s_b = rootSys.s(l.degree)
            if(lp != rootSys.SL(l.degree + s_b*rootSys.delta)[0]):
                return (str(rootSys.ordering),i,j)
def c_count_conj(rootSys:rootSystem):
    im_left_stand = [rootSys.standfac(i)[0].degree for i in rootSys.SL(rootSys.delta)]
    for r in range(len(im_left_stand)):
        new = rootSys.old_to_new_basis(im_left_stand[r])
        for k in range(len(new)):
            if new[k] > 1:
                return (str(rootSys.ordering),r)
            
def imaginary_r_suffix_prefix_conj(rootSys:rootSystem):
    imwords = rootSys.SL(rootSys.delta)
    im0 = rootSys.costfac(imwords[0])[1][:-1]
    for i in range(1,rootSys.n):
        if (word.letter_list_cmp(rootSys.costfac(imwords[i])[1],im0) != 1):
            return (str(rootSys.ordering),i)     

def im_split_conj(rootSys:rootSystem):
    im_word_list = rootSys.im_word_list()
    for i in range(1,len(im_word_list)):
        if(len(im_word_list[i].cost_fac()[0]) == len(im_word_list[i].stand_fac()[0])):
            return(str(rootSys.ordering),i)
        
def im_suffix_conj(rootSys:rootSystem):
    im_word_list = rootSys.SL(rootSys.delta)
    first_word = im_word_list[0]
    for i in range(1,len(im_word_list)):
        lyndon_prefix = first_word.longest_common_lyndon_prefix(im_word_list[i])
        l = len(lyndon_prefix)
        index = 0
        while(first_word[index] == first_word[index + l]):
            index += 1
        split = word(first_word[l:l+index+1],deg_len=len(first_word.degree))
        if(split != im_word_list[i].stand_fac()[1]):
            return (str(rootSys.ordering), i)
        
def unique_sdc_splitting_conj(rootSys:rootSystem):
    for i in rootSys.decreasing_chains():
        canonical = rootSys.sdc_decomp(i)
        for j in rootSys.get_decompositions(i):
            if rootSys.get_monotonicity(j[0]) == rootSys.get_monotonicity(j[1]) == -1:
                if(not np.all(rootSys.sdc_decomp(j[0]) + rootSys.sdc_decomp(j[1]) == canonical)):
                    return (str(rootSys.ordering), i,canonical,rootSys.sdc_decomp(j[0]) + rootSys.sdc_decomp(j[1]))

def unique_sdc_splitting_im_suffix(rootSys:rootSystem):
    cur = word.stand_fac(rootSys.SL(rootSys.delta)[0])[0]
    while len(cur) > 1:
        deg = rootSys.delta - cur.degree
        canonical = rootSys.sdc_decomp(deg)
        for j in rootSys.get_decompositions(deg):
            if rootSys.get_monotonicity(j[0]) == rootSys.get_monotonicity(j[1]) == -1:
                if(not np.all(rootSys.sdc_decomp(j[0]) + rootSys.sdc_decomp(j[1]) == canonical)):
                    return (str(rootSys.ordering), deg,canonical,rootSys.sdc_decomp(j[0]) + rootSys.sdc_decomp(j[1]))
        cur = word.stand_fac(cur)[0]

def last_letter_same(rootSys:rootSystem):
    (cur,rs) = word.stand_fac(rootSys.SL(rootSys.delta)[0])
    last = rootSys.SL(rootSys.delta)[0][-1]
    while len(cur) > 1:
        decomp = word.stand_fac(cur)
        if(decomp[1][-1] == last and decomp[1] != rs):
            return (str(rootSys.ordering),decomp[1].no_commas(),rs.no_commas())
        cur = decomp[0]

def last_letter_conj(rootSys:rootSystem):
    im_word_list = rootSys.SL(rootSys.delta)
    word = im_word_list[0]
    letter_count = np.zeros(rootSys.n + 1, dtype=int)
    i=1
    letter_count[im_word_list[0][-1].rootIndex] = 1
    while(len(word) > 1 and i < rootSys.n):
        split = word.stand_fac()
        if letter_count[split[1][-1].rootIndex] == 0:
            if(split[1][-1] != im_word_list[i][-1] or im_word_list[0].longest_common_lyndon_prefix(im_word_list[i]) != split[0]):
                return (str(rootSys.ordering),split[0].no_commas(),i)
            i += 1
            letter_count[split[1][-1].rootIndex] = 1
        word = split[0]


def sdc_not_split_conj(rootSys:rootSystem):
    im_words = rootSys.SL(rootSys.delta)
    sdcs = rootSys.get_sdcs()
    for i in range(1,rootSys.n):
        lclp = im_words[0].longest_common_lyndon_prefix(im_words[i])
        l = []
        cur = im_words[0]
        while lclp != cur:
            (cur,r) = cur.stand_fac()
            l.append(r)
        cur = im_words[i]
        while lclp != cur:
            (cur,r) = cur.stand_fac()
            while(r not in l and len(cur) > len(lclp)):
                (cur,rp) = cur.stand_fac()
                r = rp + r
            if(r not in l):
                return (str(rootSys.ordering),i)
            else:
                l.remove(r)

def im_gamma_check(rootSys:rootSystem):
    im_words = rootSys.SL(rootSys.delta)
    for i in range(1,rootSys.n):
        lclp = im_words[0].longest_common_lyndon_prefix(im_words[i])
        cur = im_words[0]
        r = im_words[0]
        while lclp != cur:
            (cur,r) = cur.stand_fac()
        suffix = im_words[i][len(lclp):]
        cur_deg = np.zeros(rootSys.n+1,dtype=int)
        for j in range(len(suffix)):
            cur_deg[suffix[j].rootIndex] += 1
            if(rootSys.contains_root(cur_deg) and rootSys.get_monotonicity(cur_deg) == -1):
                break
        alphap = cur_deg
        betap = rootSys.delta - alphap - lclp.degree
        alpha = r.degree
        beta = rootSys.delta - alpha - lclp.degree
        print(i)
        if(rootSys.dot(alpha,alphap) > 0):
            print("\\alpha, \\alpha'")
        if(rootSys.dot(alpha,betap) > 0):
            print("\\alpha, \\beta'")
        if(rootSys.dot(beta,alphap) > 0):
            print("\\beta, \\alpha'")
        if(rootSys.dot(beta,betap) > 0):
            print("\\beta, \\beta'")
            
        
def im_gamma_check_conj(rootSys:rootSystem):
    im_words = rootSys.SL(rootSys.delta)
    for i in range(1,rootSys.n):
        lclp = im_words[0].longest_common_lyndon_prefix(im_words[i])
        cur = im_words[0]
        r = im_words[0]
        while lclp != cur:
            (cur,r) = cur.stand_fac()
        suffix = im_words[i][len(lclp):]
        cur_deg = np.zeros(rootSys.n+1,dtype=int)
        for j in range(len(suffix)):
            cur_deg[suffix[j].rootIndex] += 1
            if(rootSys.contains_root(cur_deg) and rootSys.get_monotonicity(cur_deg) == -1):
                break
        alphap = cur_deg
        betap = rootSys.delta - alphap - lclp.degree
        alpha = r.degree
        beta = rootSys.delta - alpha - lclp.degree
        if(rootSys.dot(alpha,betap) <= 0 and rootSys.dot(beta,alphap) <= 0):
            return(str(rootSys.ordering),i)
    
def SL_rs_delta_smallest_once_conj(rootSys:rootSystem):
    for w in rootSys.SL(rootSys.delta):
        r = word.stand_fac(w)[1]
        for l in r[1:]:
            if l.order_index == 0:
                return str(rootSys.ordering)
            
def im_construction_conj(rootSys:rootSystem):
    im_words = rootSys.SL(rootSys.delta)
    for i in range(1,len(im_words)):
        cpref = im_words[0].longest_common_lyndon_prefix(im_words[i])
        Sw = sorted(im_words[0].S_w(len(cpref)))
        S = sorted(rootSys.parse_decreasing_chunks(im_words[i],len(cpref)))
        if Sw != S:
            return (str(rootSys.ordering),i)
        
def ins_im_word_conj(rootSys:rootSystem):
    im_words = rootSys.SL(2*rootSys.delta)
    for i in range(len(im_words)):
        if(len(rootSys.to_chunk_format(im_words[i])) != 3):
            return (str(rootSys.ordering),i,rootSys.to_chunk_format(im_words[i]))
    
def max_c(rootSys:rootSystem):
    m = 1
    arr = np.zeros(rootSys.n + 1, int)
    arr[0] = 1
    return (str(rootSys.ordering),rootSys.c(arr))
def split_im_words(rootSys:rootSystem):
    for root in rootSys.decreasing_chains():
        if(len(rootSys.costfac(rootSys.SL(rootSys.u_i(root) + rootSys.delta)[0])[0]) < sum(rootSys.delta)):
            return( str(rootSys.ordering),root)
def irr_chains_big_conj(rootSys:rootSystem):
    irr_chains = rootSys.irr_chains()
    im1 = rootSys.SL(rootSys.delta)[0]
    for r in irr_chains:
        if(im1 > rootSys.SL(rootSys.delta - r)[0]):
            return (str(rootSys.ordering),r)
def irr_chains_different_last_conj(rootSys:rootSystem):
    irr_chains = rootSys.irr_chains()
    arr = np.zeros(rootSys.n+1,dtype=int)
    for i in irr_chains:
        ell = rootSys.SL(rootSys.delta - i)[0]
        arr[ell[-1].rootIndex] += 1
    for i in arr:
        if i > 1:
            return str(rootSys.ordering)
        
def interval_conjecture(rootSys:rootSystem):
    inc_roots = rootSys.increasing_chains()
    im_words = rootSys.SL(rootSys.delta)
    for r in inc_roots:
        m_k = rootSys.m_k(r)
        if m_k != rootSys.n and rootSys.SL(r)[0] < im_words[m_k]:
            return (str(rootSys.ordering),r)

def m_1_last_letter_conj(rootSys:rootSystem):
    inc_roots = rootSys.decreasing_chains()
    letter_arr = np.zeros((rootSys.n,rootSys.n+1),dtype=int)
    for r in inc_roots:
        m = rootSys.m_k(r)
        ell = rootSys.SL(r)[0]
        if(letter_arr[m-1][ell[-1].rootIndex] == 0):
            letter_arr[m-1][ell[-1].rootIndex] = 1
    arr_count = np.zeros(rootSys.n+1,dtype=int)
    for i in range(rootSys.n):
        flag = False
        for j in range(rootSys.n+1):
            if(letter_arr[i][j] == 1 and arr_count[j] == 0):
                if(not flag):
                    arr_count[j] = 1
                    flag = True
                else:
                    return (str(rootSys.ordering),i+1)
                
def sdr_decomp(rootSys:rootSystem):
    for i in rootSys.get_sdcs():
        if rootSys.get_decomps(i)
    
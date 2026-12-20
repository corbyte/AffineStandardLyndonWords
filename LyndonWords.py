import numpy as np
import numpy.typing as npt
from functools import cmp_to_key
import networkx
import matplotlib.pyplot as plt
from collections.abc import Generator

class letter:
    """Class for letters of words"""
    order_index:int
    rootIndex:int
    def __init__(self,rootIndex:int=0,order_index:int=0):
        self.rootIndex = rootIndex
        self.order_index=order_index
    def set_index(self, i:int):
        self.order_index = i
    def __str__(self):
        return str(self.rootIndex)
    def __lt__(self, other):
        return self.order_index < other.order_index
    def __eq__(self,other):
        if not isinstance(other,self.__class__):
            return NotImplemented
        return self.order_index == other.order_index
    def __gt__(self,other):
        return self.order_index > other.order_index
    def __ne__(self,other):
        return not (self.order_index == other.order_index)
    def __hash__(self):
        return hash(self.rootIndex)
    def __le__(self, other):
        return self.order_index <= other.order_index
    def __ge__(self,other):
        return self.order_index >= other.order_index
class word:
    """Class for words, as a string of letters"""
    def __init__(self, wordArray, degree = None, deg_len = 0):
        """Initialization of word object
        
        wordArray -- iterable of letters
        degree -- number of occurrences of each letter in the wordArray, given as an iterable
        """
        self.string: npt.NDArray[np.object_] = np.array(wordArray,dtype=letter)
        self.hs = None
        if(degree is not None):
            self.degree = np.array(degree, dtype=int)
        else:
            self.degree = np.zeros(deg_len,dtype=int)
            for i in self.string:
                self.degree[i.rootIndex] += 1
        self.height = sum(self.degree)
        self.degree.flags.writeable = False
        self.cofactorizationSplit:int = -1
    def __len__(self):
        return self.height
    def __iter__(self):
        self.iter_index = 0
        return self
    def __next__(self):
        if(self.iter_index == self.height):
            self.iter_index = 0
            raise StopIteration
        x = self.string[self.iter_index]
        self.iter_index += 1
        return x
    def __getitem__(self,i):
        return self.string[i]
    def __str__(self):
        return ','.join(str(i) for i in self.string)
    def __eq__(self,other):
        if(len(self.string) != len(other.string)):
            return False
        for i in range(len(self.string)):
            if(not self.string[i] == other.string[i]):
                return False
        return True
    def __lt__(self,other):
        return word.letter_list_cmp(self.string,other.string) < 0
    def __le__(self,other):
        return (self < other) or (self == other)
    def __gt__(self, other):
        return not (self <= other)
    def __ge__(self,other):
        return not (self < other)
    def __hash__(self):
        return hash(self.string.tobytes())
    def __ne__(self,other):
        return not (self == other)
    def __add__(self,other):
        return word(np.concatenate((self.string,other.string),dtype=word),self.degree + other.degree) 
    @staticmethod
    def letter_list_cmp(first,second):
        """comparision method for two words
        
        If result is:
        
            2, then first > second and second is not a prefix of first
            
            1, then first > second and second is a prefix of first
            
            0, then first is equal to second
            
            -1, then first < second and first is a prefix of second
            
            -2, then first < second and first is not a prefix of second
        """
        lFirst = len(first)
        lSecond = len(second)
        if(lFirst < lSecond):
            minLen = lFirst
        else:
            minLen = lSecond
        for i in range(minLen):
            if(type(first[i])is not letter or type(second[i]) is not letter):
                raise ValueError("List contains non-letter object")
            if(first[i].order_index > second[i].order_index):
                return 2
            if(first[i].order_index < second[i].order_index):
                return -2
        if(lFirst < lSecond):
            return -1
        if(lFirst > lSecond):
            return 1
        return 0
    def list_cost_fac(list):
        """Cofactorization for a string of letters instead of a word"""
        smallestIndex = len(list)-1
        for i in range(len(list)-1,0,-1):
            if(word.letter_list_cmp(list[smallestIndex:],list[i:]) > 0):
                smallestIndex = i
        return smallestIndex        
    def no_commas(self):
        """returns the word without commas as a string"""
        return ''.join(str(i) for i in self.string)
    
    def longest_common_prefix(self,w):
        m = min(len(w),len(self))
        for i in range(m):
            if(w[i] != self.string[i] or i == m-1):
                return word(self[:i],deg_len=len(self.degree))
        return self
    
    def longest_common_lyndon_prefix(self,w):
        longest_prefix = self.longest_common_prefix(w)
        return longest_prefix.canon_fac()[0]
    
    def is_suffix_of(self,w):
        for i in range(-1,-len(self.string)-1,-1):
            if(self.string[i] != w[i]):
                return False
        return True
    
    def canon_fac(self) -> list["word"]:
        n = len(self.string)
        factors = []
        i = 0
        while i < n:
            j = i + 1
            k = i

            while j < n and self.string[k] <= self.string[j]:
                if self.string[k] < self.string[j]:
                    k = i
                else:
                    k += 1
                j += 1

            l = j - k

            while i <= k:
                factors.append(word(self.string[i:i + l],deg_len = len(self.degree)))
                i += l
        return factors
        
    def stand_fac(self):
        # returns the standard factorization of the word
        fac = word(self.string[:-1],deg_len = len(self.degree)).canon_fac()
        return (fac[0],word(self.string[len(fac[0]):],deg_len=len(self.degree)))

    def cost_fac(self):
        # returns the costandard factorization of the word
        fac = word(self.string[1:],deg_len = len(self.degree)).canon_fac()
        return (word(self.string[:-len(fac[-1])],deg_len = len(self.degree)),fac[-1])
    
    def S_w(self,ell_len):
        (left,right) = self.stand_fac()
        arr = []
        while (len(left) >= ell_len):
            arr.append(right)
            if(len(left) > 1):
                (left,right) = left.stand_fac()
        return arr
    
        
class parseblock:
    def __init__(self,wordArray,blocktype:str,index = 0,repeat=1,perm_index=0):
        if blocktype not in ['word','im','pim']:
            raise ValueError("blocktype must be either 'word','im', or 'pim'")
        self.__letter_arr = np.array(wordArray,dtype=object)
        self.__type = blocktype
        self.__repeat = repeat
        self.__index = index
        self.__perm_index = perm_index
    def __getitem__(self,i):
        return self.__letter_arr[i]
    def get_letter_arr(self):
        return self.__letter_arr
    def get_type(self):
        return self.__type
    def get_repeat(self):
        return self.__repeat
    def get_index(self):
        return self.__index
    def get_perm_index(self):
        return self.__perm_index
    def increment_repeat(self):
        self.__repeat += 1
    def __str__(self):
        if self.__type == 'word':
            return str(''.join([str(i) for i in self.__letter_arr]))
        if self.__type == 'im':
            return str(f"[im,{self.__index},{self.__repeat}]")
        if self.__type == 'pim':
            return str(f"[{self.__index},{self.__perm_index},{self.__repeat}]")
        raise ValueError()
    def __len__(self):
        return self.__letter_arr.size
    def __eq__(self, value):
        if type(value) is parseblock:
            return word.letter_list_cmp(self.get_letter_arr(),value.get_letter_arr()) == 0
        else:
            raise Exception
    def __ne__(self, value):
        return not self.__eq__(value)
class parseblockchain:
    def __init__(self,parseblocks):
        self.__parseblocks = np.empty(len(parseblocks),dtype=object)
        self.__parseblocks[:] = parseblocks[:]
    def __str__(self):
        return str(' '.join([str(i) for i in self.__parseblocks]))
    def __len__(self):
        return len(self.__parseblocks)
    def __getitem__(self,i):
        return self.__parseblocks[i]
class letterOrdering:
    """Class used to contain the ordering of letters in a RootSystem"""
    def __init__(self, letterOrdering:list[int]):
        letter_convert = []
        for i in range(len(letterOrdering)):
            letter_convert.append(letter(letterOrdering[i],i))
        self.order:list[letter] = letter_convert
        for i in range(len(letterOrdering)):
            self.order[i].order_index = i
    def __len__(self):
        return len(self.order)
    def __getitem__(self,index) -> letter:
        return self.order[index]
    def __str__(self):
        return '<'.join([str(i) for i in self.order])
    def __iter__(self):
        self.iterIndex = 0
        return self
    def __next__(self) -> letter:
        if(self.iterIndex == len(self.order)):
            raise StopIteration
        temp = self.order[self.iterIndex]
        self.iterIndex+=1
        return temp
    def to_letter_list(self) -> np.ndarray:
        """Returns mapping of letters to their order
        
        e.g. If order is 2<1<3<0 -> [3,1,0,2]"""
        lst = np.zeros(len(self.order),dtype=object)
        for let in self.order:
            lst[let.rootIndex] = let
        return lst
    def to_ordered_list(self) -> np.ndarray:
        """Returns letter in order
        
        e.g. 2<1<3<0 -> [2,1,3,0]"""
        return np.array(self.order,dtype=object)
class rootSystem:
    """Class to represent a rootsystem"""
    def e_bracket(self, bracketWord:word) -> bool:
        """Determines if the bracketing of a word is non-zero, and the word is real
        
        returns True if the bracketing is non-zero"""
        if(len(bracketWord) == 1):
            return True      
        (A,B) = self.costfac(bracketWord)
        if(A is None):
            return False
        if(self.is_imaginary_height(A.height)):
            re = B
            im = A
        elif(B is not None and self.is_imaginary_height(B.height)):
            re = A
            im = B
        else:
            return True
        root = re.degree - (self.delta * re.degree[0])
        if(im.hs is None):
            raise BaseException()
        return np.dot(im.hs ,(self.sym_matrix @ root[1:])) != 0
    def dot(self,v1,v2):
        v1p = (v1 - (self.delta * v1[0]))[1:]
        v2p = (v2 - (self.delta * v2[0]))[1:]
        return np.dot(v2p,self.sym_matrix @ v1p)
    
    def split_e_bracket(self,hs,realword) -> bool:
        weights = realword.degree - (self.delta * realword.degree[0])
        return np.dot(hs ,(self.sym_matrix @ weights[1:])) != 0
    def h_bracket(self,word:word) -> np.ndarray:
        """Determines the bracketing of an imaginary word
        
        Returns a vector representing the weights of the h_i
        
        It will be of length n"""
        try:
            a = self.costfac(word)[0]
        except:
            return np.zeros(self.n,dtype=int)
        word.cofactorizationSplit = a.height
        newA = (a.degree - (self.delta *a.degree[0]))
        if(np.any(newA < 0)):
            return -newA[1:]
        return newA[1:]
    def list_h_bracketing(self,letterList) -> bool:
        """Same as h_bracket but for list of letters"""
        letterlist = letterList[:word.list_cost_fac(letterList)]
        weights = self.letter_list_to_root(letterlist)
        newA = (weights - (self.delta *weights[0]))
        if(np.any(newA < 0)):
            return -newA[1:]
        return newA[1:]
    def list_e_bracketing(self,letterList):
        """Same as e_bracket but for list of letters"""
        costFacIndex = word.list_cost_fac(letterList)
        A = letterList[:costFacIndex]
        B = letterList[costFacIndex:]
        if(A is None):
            return False
        if(self.is_imaginary_height(len(A))):
            re = B
            im = A
        elif(self.is_imaginary_height(len(B))):
            re = A
            im = B
        else:
            return True
        hs = self.list_h_bracketing(im)
        realWeights = self.letter_list_to_root(re)
        weights = realWeights - (self.delta * realWeights[0])
        return np.dot(weights[1:] ,(self.sym_matrix @hs)) != 0
    def __init__(self, ordering,type:str):
        """Initialization of root system
        
        ordering -- list of ordering for the rootsystem
        type -- type of the rootsystem
        """
        self.type = type.upper()
        if( len(self.type) != 1 or self.type < 'A' or self.type > 'G' ):
            raise ValueError('Type is invalid')
        self.n = len(ordering)-1
        self.ordering:letterOrdering = letterOrdering(ordering)
        self.rootToWordDictionary:dict = {}
        self.minWord:word = word([],[])
        def degreeGeneration(letter):
            #Generates simple root vectors
            arr = np.zeros(len(self.ordering),dtype=int)
            arr[letter.rootIndex] = 1
            return arr
        for i in [word([i],degreeGeneration(i)) for i in self.ordering.order]:
            if(self.minWord is None):
                self.minWord = i
            elif(self.minWord > i):
                self.minWord = i
            i.cofactorizationSplit = 0
            self.rootToWordDictionary[i.degree.tobytes()] = [i]
        self.baseRoots = rootSystem.get_base_roots(self.type,self.n)
        self.baseRoots.flags.writeable = False
        self.__root_to_base_root_index = dict()
        for i in range(len(self.baseRoots)):
            self.__root_to_base_root_index[self.baseRoots[i].tobytes()] = i
        self.__m_k_dict:dict[bytes,int] = dict()
        self.__M_k_dict:dict[bytes,int] = dict()
        self.__M_prime_k_dict:dict[bytes,int] = dict()
        self.__s_dict:dict[bytes,int] = dict()
        self.__monotonicity_dict = dict()
        self.__u_i_dict:dict[bytes,dict[int,npt.NDArray[np.int64]]] = dict()
        self.__l_i_dict:dict[bytes,dict[int,npt.NDArray[np.int64]]] = dict()
        self.__sdc_decomp_dict:dict[bytes, npt.NDArray[np.int64]] = dict()
        self.__y_i:npt.NDArray[np.int64] = np.zeros((self.n,self.n+1),dtype=np.int64)
        self.__baseRoot_set = set()
        self.__baseRoot_set.update([i.tobytes() for i in self.baseRoots])
        self.numberOfBaseRoots = len(self.baseRoots)
        self.cartan_matrix = rootSystem.get_cartan_matrix(self.type,self.n)
        self.delta = rootSystem.get_delta(self.type,self.n)
        self.delta.flags.writeable = False
        self.deltaHeight = sum(self.delta)
        self.vectors_norm2 = rootSystem.basis_vector_norm2(self.type,self.n)
        self.sym_matrix = self.get_sym_matrix()
        self._maxWord:word  = self.SL(degreeGeneration(self.ordering[-1]))[0]
        self.deltaGenned = 0
        self.__irr_chains:np.ndarray = np.empty(0,dtype=int)
        self.__matrix_old_to_new_basis:np.ndarray = np.zeros((self.n,self.n),dtype=int)
    @staticmethod
    def get_base_roots(type,n) -> npt.NDArray[np.int64]:
        """Returns roots of height <= delta for a certain type and n"""
        if(type == 'A'):
            return rootSystem.A_roots(n)
        elif(type == 'B'):
            return rootSystem.B_roots(n)
        elif(type == 'C'):
            return rootSystem.C_roots(n)
        elif(type =='D'):
            return rootSystem.D_roots(n)
        elif(type == 'E'):
            return rootSystem.E_roots(n)
        elif(type == 'F'):
            return rootSystem.F_roots()
        elif(type == 'G'):
            return rootSystem.G_roots()
        raise ValueError("Invalid Type")
    @staticmethod
    def get_delta(type,n) -> np.ndarray:
        """Returns delta for a certain type and n"""
        if(type == 'A'):
            return rootSystem.A_delta(n)
        elif (type == 'B'):
            return rootSystem.B_delta(n) 
        elif(type == 'C'):
            return rootSystem.C_delta(n)
        elif(type == 'D'):
            return rootSystem.D_delta(n)
        elif(type == 'E'):
            return rootSystem.E_delta(n)
        elif(type == 'F'):
            return rootSystem.F_delta()
        elif(type == 'G'):
            return rootSystem.G_delta()
        raise ValueError("Incorrect value for type")
    @staticmethod
    def A_roots(n:int) -> np.ndarray:
        size = n + 1
        arr = []
        for length in range(1,n+1):
            for start in range(0,n - length + 1):
                comb = np.zeros(size,dtype=int)
                for k in range(start,start+length):
                    comb[k+1] = 1
                arr.append(comb)
        rootSystem.__gen_affine_base_roots(arr,rootSystem.A_delta(n))
        arr.sort(key = sum)
        return np.array(arr) 
    @staticmethod
    def B_roots(n:int) -> np.ndarray:
        size = n+1
        arr = []
        for i in range(1,n+1):
            comb = np.zeros(size,dtype=int)
            comb[i] = 1
            arr.append(comb)
        for length in range(2,2*n):
            #i
            if(length <= n):
                comb = np.zeros(size,dtype=int)
                for i in range(n-length,n):
                    comb[i+1] = 1
                arr.append(comb)
                if(length != n):
                    #ei - ej
                    for start in range(0,n - length):
                        comb = np.zeros(size,dtype=int)
                        for k in range(start,start+length):
                            comb[k+1] = 1
                        arr.append(comb)
            #ei + ej
            if(length >= 3):
                comb = np.zeros(size,dtype=int)
                comb[n] = 2
                for i in range(n-min(length-1,n),n-1):
                    comb[i+1] = 1
                oneIndex = n-min(length-1,n)
                twoIndex = n-1
                while(sum(comb) < length):
                    twoIndex -= 1
                    comb[twoIndex+1] = 2
                while(oneIndex < twoIndex):
                    arr.append(np.array(comb,dtype=int))
                    twoIndex -= 1
                    comb[twoIndex+1] = 2
                    comb[oneIndex+1] = 0
                    oneIndex+=1
        rootSystem.__gen_affine_base_roots(arr,rootSystem.B_delta(n))
        arr.sort(key = sum)
        return np.array(arr)
    @staticmethod
    def C_roots(n:int) -> np.ndarray:
        size = n+1
        arr = []
        for i in range(n):
            comb = np.zeros(size,dtype=int)
            comb[i+1] = 1
            arr.append(comb)
        for length in range(2,2*n):
            if(length <= 2*n -2):
                #i+j
                comb = np.zeros(size,dtype=int)
                i = n-1
                while i >= 0 and n-i <= length:
                    comb[i+1] = 1
                    i -= 1
                oneIndex = i+1
                twoIndex = n-1
                while(sum(comb) < length):
                    twoIndex -= 1
                    comb[twoIndex+1] = 2
                while(oneIndex < twoIndex):
                    arr.append(np.copy(comb))
                    twoIndex -= 1
                    comb[twoIndex+1] = 2
                    comb[oneIndex+1] = 0
                    oneIndex+=1
            #i-j
            if(length < n):
                for start in range(0,n-length):
                    comb = np.zeros(size,dtype=int)
                    for k in range(start,start+length):
                        comb[k+1] =1
                    arr.append(comb)
            #2i
            if(length % 2 == 1):
                comb=np.zeros(size,dtype=int)
                comb[n] = 1
                for k in range(n-2,n-2-length//2,-1):
                    comb[k+1] = 2
                arr.append(comb)
        rootSystem.__gen_affine_base_roots(arr,rootSystem.C_delta(n))
        arr.sort(key = sum)
        return np.array(arr)
    @staticmethod
    def D_roots(n:int) -> np.ndarray:
        size = n+1
        arr = []
        for i in range(n):
            comb = np.zeros(size,dtype=int)
            comb[i+1] = 1
            arr.append(comb)
        for length in range(2,2*n-2):
            #i-j
            for start in range(0,n - length):
                comb = np.zeros(size,dtype=int)
                for k in range(start,start+length):
                    comb[k+1] = 1
                arr.append(comb)
            #i+j
            if(length < n):
                comb=np.zeros(size,dtype=int)
                comb[n] =1
                for i in range(n-1-length,n-2):
                    comb[i+1] = 1
                arr.append(np.copy(comb))
            if(length >= 3):
                comb=np.zeros(size,dtype=int)
                comb[n] = 1
                comb[n-1] = 1
                for i in range(n-min(length,n),n-2):
                    comb[i+1] = 1
                oneIndex = n-min(length,n)
                twoIndex = n-2
                while(sum(comb) < length):
                    twoIndex -= 1
                    comb[twoIndex+1] = 2
                while(oneIndex < twoIndex):
                    arr.append(np.copy(comb))
                    twoIndex -= 1
                    comb[twoIndex+1] = 2
                    comb[oneIndex+1] = 0
                    oneIndex+=1
        rootSystem.__gen_affine_base_roots(arr,rootSystem.D_delta(n))
        arr.sort(key = sum)
        return np.array(arr,dtype=int)
    @staticmethod
    def E_roots(n:int,affine:bool=True) ->np.ndarray:
        arr = []
        roots  = []
        if(n==6):
            roots = [
                [1,0,0,0,0,0],[0,1,0,0,0,0],[0,0,1,0,0,0],[0,0,0,1,0,0],[0,0,0,0,1,0],[0,0,0,0,0,1],
                [1,1,0,0,0,0],[0,1,1,0,0,0],[0,0,1,1,0,0],[0,0,1,0,0,1],[0,0,0,1,1,0],[1,1,1,0,0,0],
                [0,1,1,1,0,0],[0,0,1,1,1,0],[0,1,1,0,0,1],[0,0,1,1,0,1],[0,1,1,1,0,1],[1,1,1,1,0,0],
                [1,1,1,0,0,1],[0,1,1,1,1,0],[0,0,1,1,1,1],[1,1,1,1,0,1],[0,1,2,1,0,1],[1,1,1,1,1,0],
                [0,1,1,1,1,1],[1,1,1,1,1,1],[1,1,2,1,0,1],[0,1,2,1,1,1],[1,1,2,1,1,1],[1,2,2,1,0,1],
                [0,1,2,2,1,1],[1,1,2,2,1,1],[1,2,2,1,1,1],[1,2,2,2,1,1],[1,2,3,2,1,1],[1,2,3,2,1,2]
            ]
        elif(n==7):
            roots = [
                [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 1, 1, 0],
                [0, 0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 1],
                [1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 1], [0, 1, 1, 0, 0, 0, 1], [0, 1, 1, 1, 0, 0, 1],
                [0, 0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0, 1], [1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0, 0, 1], [0, 1, 1, 1, 1, 0, 1], [0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 1, 1],
                [0, 1, 2, 1, 0, 0, 1], [1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 1], [1, 1, 1, 1, 1, 0, 1],
                [1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1], [0, 1, 2, 1, 1, 0, 1], [1, 1, 2, 1, 0, 0, 1],
                [1, 1, 1, 1, 1, 1, 1], [1, 1, 2, 1, 1, 0, 1], [0, 1, 2, 2, 1, 0, 1], [0, 1, 2, 1, 1, 1, 1],
                [1, 2, 2, 1, 0, 0, 1], [0, 1, 2, 2, 1, 1, 1], [1, 1, 2, 1, 1, 1, 1], [1, 2, 2, 1, 1, 0, 1],
                [1, 1, 2, 2, 1, 0, 1], [0, 1, 2, 2, 2, 1, 1], [1, 2, 2, 2, 1, 0, 1], [1, 1, 2, 2, 1, 1, 1],
                [1, 2, 2, 1, 1, 1, 1], [1, 2, 2, 2, 1, 1, 1], [1, 1, 2, 2, 2, 1, 1], [1, 2, 3, 2, 1, 0, 1],
                [1, 2, 3, 2, 1, 1, 1], [1, 2, 2, 2, 2, 1, 1], [1, 2, 3, 2, 1, 0, 2], [1, 2, 3, 2, 2, 1, 1],
                [1, 2, 3, 2, 1, 1, 2], [1, 2, 3, 3, 2, 1, 1], [1, 2, 3, 2, 2, 1, 2], [1, 2, 3, 3, 2, 1, 2],
                [1, 2, 4, 3, 2, 1, 2], [1, 3, 4, 3, 2, 1, 2], [2, 3, 4, 3, 2, 1, 2]
            ]
        elif(n==8):
            roots = [
                [1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],[0,0,1,0,0,0,0,0],[0,0,0,1,0,0,0,0],[0,0,0,0,1,0,0,0],[0,0,0,0,0,1,0,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,1],
                [1,1,0,0,0,0,0,0],[0,1,1,0,0,0,0,0],[0,0,1,1,0,0,0,0],[0,0,0,1,1,0,0,0],[0,0,0,0,1,1,0,0],[0,0,0,0,1,0,0,1],[0,0,0,0,0,1,1,0],[1,1,1,0,0,0,0,0],
                [0,1,1,1,0,0,0,0],[0,0,1,1,1,0,0,0],[0,0,0,1,1,1,0,0],[0,0,0,0,1,1,1,0],[0,0,0,1,1,0,0,1],[0,0,0,0,1,1,0,1],[0,0,0,1,1,1,0,1],[1,1,1,1,0,0,0,0],
                [0,1,1,1,1,0,0,0],[0,0,1,1,1,1,0,0],[0,0,1,1,1,0,0,1],[0,0,0,1,1,1,1,0],[0,0,0,0,1,1,1,1],[0,0,1,1,1,1,0,1],[1,1,1,1,1,0,0,0],[0,1,1,1,1,1,0,0],
                [0,1,1,1,1,0,0,1],[0,0,0,1,2,1,0,1],[0,0,1,1,1,1,1,0],[0,0,0,1,1,1,1,1],[0,0,1,1,1,1,1,1],[1,1,1,1,1,1,0,0],[1,1,1,1,1,0,0,1],[0,1,1,1,1,1,1,0],
                [0,1,1,1,1,1,0,1],[0,0,1,1,2,1,0,1],[0,0,0,1,2,1,1,1],[0,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,0],[0,0,1,1,2,1,1,1],[0,0,1,2,2,1,0,1],[1,1,1,1,1,1,0,1],
                [0,1,1,1,2,1,0,1],[0,0,0,1,2,2,1,1],[1,1,1,1,2,1,0,1],[0,1,1,2,2,1,0,1],[1,1,1,1,1,1,1,1],[0,1,1,1,2,1,1,1],[0,0,1,1,2,2,1,1],[0,0,1,2,2,1,1,1],
                [1,1,1,2,2,1,0,1],[0,1,2,2,2,1,0,1],[0,0,1,2,2,2,1,1],[0,1,1,2,2,1,1,1],[1,1,1,1,2,1,1,1],[0,1,1,1,2,2,1,1],[1,1,1,1,2,2,1,1],[1,1,2,2,2,1,0,1],
                [1,1,1,2,2,1,1,1],[0,1,1,2,2,2,1,1],[0,1,2,2,2,1,1,1],[0,0,1,2,3,2,1,1],[1,2,2,2,2,1,0,1],[0,1,1,2,3,2,1,1],[1,1,2,2,2,1,1,1],[0,1,2,2,2,2,1,1],
                [1,1,1,2,2,2,1,1],[0,0,1,2,3,2,1,2],[1,1,2,2,2,2,1,1],[1,1,1,2,3,2,1,1],[1,2,2,2,2,1,1,1],[0,1,2,2,3,2,1,1],[0,1,1,2,3,2,1,2],[0,1,2,3,3,2,1,1],
                [1,2,2,2,2,2,1,1],[0,1,2,2,3,2,1,2],[1,1,2,2,3,2,1,1],[1,1,1,2,3,2,1,2],[0,1,2,3,3,2,1,2],[1,1,2,3,3,2,1,1],[1,2,2,2,3,2,1,1],[1,1,2,2,3,2,1,2],
                [1,2,2,3,3,2,1,1],[1,1,2,3,3,2,1,2],[1,2,2,2,3,2,1,2],[0,1,2,3,4,2,1,2],[1,2,3,3,3,2,1,1],[1,1,2,3,4,2,1,2],[1,2,2,3,3,2,1,2],[0,1,2,3,4,3,1,2],
                [1,2,3,3,3,2,1,2],[1,2,2,3,4,2,1,2],[1,1,2,3,4,3,1,2],[0,1,2,3,4,3,2,2],[1,2,2,3,4,3,1,2],[1,2,3,3,4,2,1,2],[1,1,2,3,4,3,2,2],[1,2,3,4,4,2,1,2],
                [1,2,3,3,4,3,1,2],[1,2,2,3,4,3,2,2],[1,2,3,3,4,3,2,2],[1,2,3,4,4,3,1,2],[1,2,3,4,4,3,2,2],[1,2,3,4,5,3,1,2],[1,2,3,4,5,3,1,3],[1,2,3,4,5,3,2,2],
                [1,2,3,4,5,4,2,2],[1,2,3,4,5,3,2,3],[1,2,3,4,5,4,2,3],[1,2,3,4,6,4,2,3],[1,2,3,5,6,4,2,3],[1,2,4,5,6,4,2,3],[1,3,4,5,6,4,2,3],[2,3,4,5,6,4,2,3]
            ]
        else:
            raise ValueError("Please enter 6,7,8")
        for i in roots:
            if(affine):
                i = np.insert(i,0,0)
            arr.append(np.array(i,dtype=int))
        if(affine):
            rootSystem.__gen_affine_base_roots(arr,rootSystem.E_delta(n))
        arr.sort(key = sum)
        return np.array(arr)
    @staticmethod
    def F_roots(affine:bool=True) -> np.ndarray:
        arr = []
        for i in [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,0,1,1],[0,1,1,1],
                  [0,1,2,2],[0,1,2,1],[1,1,1,1],[1,1,2,1],[1,2,2,1],[1,2,3,1],
                  [0,1,2,0],[1,1,2,0],[1,2,2,0],[1,2,2,2],[1,1,1,0],[0,1,1,0],
                  [1,3,4,2],[2,3,4,2],[1,1,2,2],[1,2,3,2],[1,1,0,0],[1,2,4,2]]:
            if(affine):
                i = np.insert(i,0,0)
            arr.append(np.array(i,dtype=int))
        if(affine):
            rootSystem.__gen_affine_base_roots(arr,rootSystem.F_delta())
        arr.sort(key = sum)
        return np.array(arr)
    @staticmethod
    def G_roots(affine:bool=True)-> np.ndarray:
        arr = []
        for i in [[1,0],[0,1],[1,1],[1,2],[1,3],[2,3]]:
            if(affine):
                i = np.insert(i,0,0)
            arr.append(np.array(i,dtype=int))
        if(affine):
            rootSystem.__gen_affine_base_roots(arr,rootSystem.G_delta())
        arr.sort(key = sum)
        return np.array(arr)
    @staticmethod
    def __gen_affine_base_roots(arr,delta:np.ndarray):
        """Generates the affine roots from the simple lie algebra
        
        Used in the get roots function"""
        for i in arr:
            if(i[0] == 1):
                break
            arr.append(delta - i)
        arr.append(delta)
    def costfac(self,wordToFactor:word) -> tuple[word,word]:
        """Returns the costandard factorization of a word as a tuple of 2 words"""
        if(wordToFactor.height == 1):
            raise ValueError("word must be of height > 1")
        degree = np.copy(wordToFactor.degree)
        degree[wordToFactor.string[0].rootIndex] -= 1
        degree[wordToFactor.string[0].rootIndex] += 1
        for i in range(1,wordToFactor.height):
            degree[wordToFactor.string[i-1].rootIndex] -= 1
            rightWords = self.__get_words(degree)
            rightWord = None
            for rWord in rightWords:
                flag = True
                for j in range(sum(degree)):
                    if(rWord.string[j].order_index != wordToFactor.string[i+j].order_index):
                        flag=False
                        break
                if(flag):
                    rightWord = rWord
                    break
            if(rightWord is None):
                continue
            leftWord = None
            leftWords = self.__get_words(wordToFactor.degree-degree)    
            for lWord in leftWords:
                flag = True
                for j in range(lWord.height):
                    if(lWord.string[j].order_index != wordToFactor.string[j].order_index):
                        flag=False
                        break
                if(flag):
                    leftWord = lWord
                    break
            if(leftWord is None):
                continue
            return (leftWord,rightWord)
        raise RuntimeError("costfac function not returning")
    def standfac(self,wordToFactor:word) -> tuple[word,word]:
        """Returns the standard factorization of a word as a tuple of 2 words"""
        if(wordToFactor.height == 1):
            raise ValueError("word must be of height > 1")
        degree = np.copy(wordToFactor.degree)
        for i in range(wordToFactor.height-1,0,-1):
            degree[wordToFactor.string[i].rootIndex] -= 1
            leftWords = self.__get_words(degree)
            for lWord in leftWords:
                if(word.letter_list_cmp(lWord.string,wordToFactor.string[:i]) == 0):
                    for rWord in self.__get_words(wordToFactor.degree - degree):
                        if(word.letter_list_cmp(rWord.string,wordToFactor.string[i:]) == 0):
                            return (lWord,rWord)
        raise RuntimeError("standfac function not returning")
    def __get_words(self, combination:np.ndarray):
        """Gets all words corresponding to a certain root"""
        return self.rootToWordDictionary.get(combination.tobytes(),[])
    def SL(self, combination) -> list[word]:
        """Gets all words corresponding to a certain root"""
        if(self.contains_root(combination)):
            ret = self.__get_words(np.array(combination, dtype=int))
            if(len(ret) == 0):
                self.generate_up_to_height(sum(combination))
                ret = self.__get_words(np.array(combination, dtype=int))
            return ret
        raise ValueError("Invalid combination")
    def get_chain(self,root,min_delta = 0) -> list[word]:
        """Gets the string of word weight, weight+\\delta \\cdots for all generated words"""
        if(min_delta > 0):     
            self.generate_up_to_delta(min_delta)
        if(self.is_imaginary_height(sum(root))):
            base_root = self.delta
        else:
            base_root = self.mod_delta(root)[0]
        matches = []
        k=0
        newWord = self.__get_words(base_root + k*self.delta)
        while len(newWord) > 0:
            matches.extend(newWord)
            k+=1
            newWord=self.__get_words(base_root + k*self.delta)
        return matches
    def is_imaginary_height(self,height:int):
        """Checks if a word has imaginary height"""
        return height % self.deltaHeight == 0
    def __gen_word(self, combinations:np.ndarray):
        """Function called to generate a new word"""
        height = sum(combinations)
        if(height == 1):
            return
        self.deltaGenned = self.mod_delta(combinations)[1]
        imaginary = self.is_imaginary_height(height)
        potentialOptions = []
        maxWord  = self.minWord
        maxLeft = self.minWord
        validBase = np.repeat(True,self.numberOfBaseRoots)
        kDelta = np.zeros(len(self.ordering),dtype=int)
        i = self.baseRoots[0]
        iSum=0
        while(iSum < height and sum(kDelta) < height):
            for baseWordIndex in range(self.numberOfBaseRoots):
                if(not validBase[baseWordIndex]):
                    continue
                i = self.baseRoots[baseWordIndex] + kDelta
                iSum = sum(i)
                if(iSum >= height):
                    break
                if(imaginary and height > self.deltaHeight and ((iSum >= self.deltaHeight and height - iSum >= self.deltaHeight)
                   or (not self.is_imaginary_height(iSum) and self.__monotonicity_dict[self.mod_delta(i)[0].tobytes()] < 0))):
                    #The left standard factor of SL_i(k\\delta) has length greater than |(k-1)\\delta| and the left factor should be increasing
                    continue
                j = combinations-i
                if(len(self.__get_words(j)) == 0):
                    validBase[baseWordIndex] = False
                    continue
                if(iSum < self.deltaHeight and not self.is_imaginary_height(height - iSum)):
                    validBase[self.__root_to_base_root_index[self.mod_delta(j)[0].tobytes()]] = False
                eitherRootImaginary = (self.is_imaginary_height(iSum) or self.is_imaginary_height(height-iSum))
                if(imaginary and eitherRootImaginary):
                    continue
                if eitherRootImaginary:
                    word1 = self.__get_words(self.delta)[self.M_k(combinations) - 1]
                    word2 = self.__get_words(combinations - self.delta)[0]
                    validBase[self.__root_to_base_root_index[self.delta.tobytes()]] = False
                    validBase[self.__root_to_base_root_index[self.mod_delta(combinations)[0].tobytes()]] = False
                else:
                    if(iSum < self.deltaHeight and height > self.deltaHeight and (self.__monotonicity_dict[i.tobytes()] != self.__monotonicity_dict[self.mod_delta(j)[0].tobytes()])):
                        if(self.__monotonicity_dict[i.tobytes()] < 0):
                            word1 = self.__get_words(i)[0]
                            word2 = self.__get_words(j)[0]
                        else:
                            word1 = self.__get_words(combinations - self.mod_delta(j)[0])[0]
                            word2 = self.__get_words(self.mod_delta(j)[0])[0]
                        validBase[baseWordIndex] = False
                    else:
                        word1 = self.__get_words(i)[0]
                        word2 = self.__get_words(j)[0]
                        
                if(word1< word2):
                    (a,b) = (word1,word2)
                else:
                    (a,b) = (word2,word1)
                if(not imaginary):
                    #Sufficient to check that a is max L_\\alpha
                    if word.letter_list_cmp(a.string,maxLeft.string) < 0:
                        continue
                    maxLeft = a
                    maxWord = a+b
                if(imaginary):
                    potentialOptions.append(a+b)
                    continue
            kDelta+= self.delta
        if not imaginary:
            maxWord.cofactorizationSplit = len(self.costfac(maxWord)[0])
            self.rootToWordDictionary[combinations.tobytes()] = [maxWord]
        else:
            if(height == self.deltaHeight):
                potentialOptions.sort(reverse=True)
                matrix = np.zeros((self.n,self.n), dtype = int)
                liPotentialOptions = []
                index = 0
                row = 0
                while(row < self.n):
                    potentialOptions[index].hs = self.h_bracket(potentialOptions[index])
                    matrix[row] = potentialOptions[index].hs
                    if(np.linalg.matrix_rank(matrix) == row+1):
                        liPotentialOptions.append(potentialOptions[index])
                        row+=1
                    index += 1
                self.rootToWordDictionary[combinations.tobytes()] = liPotentialOptions
                #self.__gen_m_k_M_k_dict()
                self.__gen_monotonicity_dict()
                #self.__gen_irr_chains()
                #self.__gen_M_prime_dict()
                #self.__gen_u_i_dict()
                #self.__gen_s_dict()
            else:
                potentialOptions.sort(reverse=True)
                liPotentialOptions = []
                index = 0
                for i in range(len(potentialOptions)):
                    potentialOptions[i].hs = self.h_bracket(potentialOptions[i])
                    left_cofac = self.letter_list_to_root(potentialOptions[i][potentialOptions[i].cofactorizationSplit:])
                    if(self.is_imaginary_height(sum(left_cofac))):
                        continue
                    if(self.m_k(left_cofac) > index):
                        liPotentialOptions.append(potentialOptions[i])
                        index += 1
                        if(index == self.n):
                            break
                self.rootToWordDictionary[combinations.tobytes()] = liPotentialOptions

    def __gen_monotonicity_dict(self):
        for root in self.baseRoots[:-1]:
            if(root[0] > 0):
                continue
            monotonicty = 0
            word = self.SL(self.mod_delta(root)[0])[0]
            delta_minus = self.SL(self.delta - self.mod_delta(root)[0])[0]
            if(word > delta_minus):
                monotonicty = -1
            else:
                monotonicty = 1
            self.__monotonicity_dict[root.tobytes()] = monotonicty
            self.__monotonicity_dict[(self.delta - root).tobytes()] = -monotonicty
 
    def __gen_u_i_dict(self):
        roots = self.baseRoots[:-1]
        convertedRoots = [self.old_to_new_basis(r) for r in roots]
        pairs = list(zip(convertedRoots,roots))
        pairs = list(filter(lambda x: sum(x[0]) < 0,pairs))
        pairs.sort(key=lambda x: -sum(x[0]))
        convertedRoots = [x[0] for x in pairs]
        roots = [x[1] for x in pairs]
        imwords = self.SL(self.delta)
        for root_index in convertedRoots:
            self.__u_i_dict[root_index.tobytes()] = dict()
        for root_index in range(len(convertedRoots)):
            croot = convertedRoots[root_index]
            if sum(convertedRoots[root_index]) > 0:
                continue
            baseWord = self.SL(roots[root_index])[0]
            if sum(croot) == -1:
                for index in range(self.n):
                    if(baseWord > imwords[index] and self.M_prime_k(roots[root_index]) <= index):
                        self.__u_i_dict[croot.tobytes()][index] = roots[root_index]
                continue
            for index in range(self.n):
                if(baseWord < imwords[index] or self.M_prime_k(roots[root_index]) > index):
                    continue
                max_root = roots[root_index]
                for j in range(root_index):
                    right = convertedRoots[j]
                    left = croot - convertedRoots[j]
                    left_u_i = self.__u_i_dict.get(left.tobytes())
                    if(left_u_i is None):
                        continue
                    left_u_i = left_u_i.get(index)
                    if(left_u_i is None):
                        continue
                    right_u_i = self.__u_i_dict.get(right.tobytes())
                    if(right_u_i is None):
                        continue
                    right_u_i = right_u_i.get(index)
                    if(right_u_i is None):
                        continue
                    if(sum(max_root) < sum(left_u_i) + sum(right_u_i)):
                        max_root = left_u_i + right_u_i
                self.__u_i_dict[croot.tobytes()][index] = max_root
    def __gen_y_i(self):
        irr_chains = self.irr_chains()
        for i in range(self.n):
            base = irr_chains[i]
            while(not self.is_imaginary_height(sum(self.costfac(self.SL(base)[0])[1].degree))):
                base = base + self.delta
            self.__y_i[i] = base - self.delta
        self.__y_i.flags.writeable = False
    def __gen_l_i_dict(self):
        roots = self.baseRoots[:-1]
        convertedRoots = [self.old_to_new_basis(r) for r in roots]
        pairs = list(zip(convertedRoots,roots))
        pairs = list(filter(lambda x: sum(x[0]) > 0,pairs))
        pairs.sort(key=lambda x: sum(x[0]))
        convertedRoots = [x[0] for x in pairs]
        roots = [x[1] for x in pairs]
        y_i_words = [self.SL(self.y_i(i+1))[0] for i in range(self.n)]
        for root_index in convertedRoots:
            self.__l_i_dict[root_index.tobytes()] = dict()
        for root_index in range(len(convertedRoots)):
            croot = convertedRoots[root_index]
            if sum(croot) < 0:
                continue
            index = self.n
            curroot = roots[root_index].copy()
            m_k = self.m_k(curroot)
            y_i = y_i_words[index-1]
            while(index >= m_k):
                while(self.SL(curroot)[0] < y_i):
                    curroot += self.delta
                self.__l_i_dict[croot.tobytes()][index] = curroot
                index -= 1
        
            
                     


    def __gen_m_k_M_k_dict(self):
        for root in self.baseRoots[:-1]:
            if(root[0] > 0):
                continue
            convex_set = self.__imaginary_convex_set(root)
            self.__m_k_dict[root.tobytes()] = convex_set[-1]
            self.__m_k_dict[(self.delta - root).tobytes()] = convex_set[-1]
            self.__M_k_dict[root.tobytes()] = convex_set[0]
            self.__M_k_dict[(self.delta - root).tobytes()] = convex_set[0]

    def __gen_M_prime_dict(self):
        roots = self.baseRoots[:-1]
        convertedRoots = [self.old_to_new_basis(r) for r in roots]
        pairs = list(zip(convertedRoots,roots))
        pairs = list(filter(lambda x: sum(x[0]) < 0,pairs))
        pairs.sort(key=lambda x: -sum(x[0]))
        convertedRoots = [x[0] for x in pairs]
        roots = [x[1] for x in pairs]
        if(not self.__M_k_dict):
            self.__gen_m_k_M_k_dict()
        base_M_k = np.array([self.__M_k_dict[i.tobytes()] for i in self.__irr_chains])
        for i in range(len(convertedRoots)):
            croot = convertedRoots[i]
            if sum(convertedRoots[i]) > 0:
                continue
            min_M_prime = self.n
            for j in range(self.n):
                if(croot[j] < 0 and base_M_k[j] < min_M_prime):
                    min_M_prime = base_M_k[j] 
            self.__M_prime_k_dict[croot.tobytes()] = min_M_prime
            self.__M_prime_k_dict[(-croot).tobytes()] = min_M_prime
    def __gen_s_dict(self):
        dec_chains =  self.decreasing_chains()
        convertedChains = [self.old_to_new_basis(r) for r in dec_chains]
        pairs = list(zip(convertedChains,dec_chains))
        pairs.sort(key=lambda x: -sum(x[0]))
        convertedChains = [x[0] for x in pairs]
        base_M_1 = np.zeros(self.n,dtype=np.int64)
        if( not self.__M_prime_k_dict):
            self.__gen_M_prime_dict()
        for i in range(self.n):
            arr = np.zeros(self.n,dtype=np.int64)
            arr[i] = -1
            base_M_1[i] = self.__M_prime_k_dict[arr.tobytes()]
        for i in range(len(convertedChains)):
            chain = convertedChains[i]
            M_prime = self.__M_prime_k_dict[chain.tobytes()]
            count = 0
            for j in range(self.n):
                count += -chain[j] * int(base_M_1[j] == M_prime)
            self.__s_dict[chain.tobytes()] = count
    
    def get_words_by_base(self):
        """Gets words grouped together by base word
        
        Used primarily for csv output"""
        returnarr = []
        for i in self.baseRoots:
            returnarr.append(np.array(self.get_chain(i)))
        return np.array(returnarr)
    
    def get_monotonicity(self, root,cached=True):
        """Gets monotonicity of a chain of words
        
        < 0 decreasing
        = 0 imaginary
        > 0 increasing
        """
        self.generate_up_to_delta(1)
        if(self.is_imaginary_height(sum(root))):
            return 0
        if(cached):
            return self.__monotonicity_dict[self.mod_delta(root)[0].tobytes()]
        words = self.get_chain(root)
        monotonicity=0
        for j in range(1,len(words)):
            monotonicity = 0
            if(words[j-1] < words[j]):
                if(monotonicity == -1):
                    monotonicity = 0
                    break
                monotonicity = 1
            else:
                if(monotonicity == 1):
                    monotonicity = 0
                    break
                monotonicity = -1
        return monotonicity
    def increasing_chains(self) -> list[npt.NDArray[np.int64]]:
        monotone_inc = []
        for i in self.baseRoots[:-1]:
            res = self.get_monotonicity(i)
            if(res == 1):
                monotone_inc.append(i)
        return monotone_inc     
    def decreasing_chains(self) -> list[npt.NDArray[np.int64]]:
        monotone_dec = []
        for i in self.baseRoots[:-1]:
            res = self.get_monotonicity(i)
            if(res == -1):
                monotone_dec.append(i)
        return monotone_dec   
    def check_convexity(self,deltagen=2,word_convexity=False):
        """Checks convexity on the rootsystem"""
        self.generate_up_to_delta(deltagen)
        for w in list(self.rootToWordDictionary.values()):
            if(len(w) > 1):
                continue
            currentWord:word = w[0]
            leftWord:word = self.minWord
            rightWord:word = self.minWord
            for decomp in self.get_decompositions(currentWord.degree):
                if(self.is_imaginary_height(sum(decomp[0])) or self.is_imaginary_height(sum(decomp[1]))):
                    if(not word_convexity):
                        continue
                    leftim = False
                    if(self.is_imaginary_height(sum(decomp[0]))):
                        imheight = decomp[0]
                        reword = self.SL(decomp[1])[0]
                        leftim = True
                    else:
                        imheight = decomp[1]
                        reword = self.SL(decomp[0])[0]
                    max_found = False
                    for i in self.SL(imheight):
                        if(not max_found and self.split_e_bracket(i.hs,reword)):
                            if(leftim):
                                leftWord = i
                                rightWord = reword
                                max_found = True
                            else:
                                rightWord = i
                                leftWord = reword
                                max_found = True
                        if(max_found and 
                           ((i < currentWord) != (i < reword))):
                            yield (currentWord,self.SL(decomp[0])[0],self.SL(decomp[1])[0])
                            break
                else:
                    leftWord = self.SL(decomp[0])[0]
                    rightWord = self.SL(decomp[1])[0]
                if(leftWord > rightWord):
                    continue
                if(leftWord > currentWord):
                    yield (currentWord,self.SL(decomp[0])[0],self.SL(decomp[1])[0])
                if(rightWord < currentWord):
                    yield (currentWord,self.SL(decomp[0])[0],self.SL(decomp[1])[0])
    def __get_decompositions(self,root) -> list[tuple[np.ndarray,np.ndarray]]:
        """Gets all decompositions of a root"""
        if(root is not np.array):
            root = np.array(root)
        returnarr = []
        delta = 0
        while(delta*self.deltaHeight< sum(root)):
            for i in self.baseRoots:
                if len(self.__get_words(root-i - delta*self.delta)) > 0:
                    returnarr.append((i + delta*self.delta,root-i-delta*self.delta))
            delta+= 1 
        return returnarr
    def get_decompositions(self,rootToDecompose, realonly=False, chain_filter = lambda root,left_decomp: True, 
                           left_mono=0, right_mono=0) -> Generator[tuple[npt.NDArray[np.int64],npt.NDArray[np.int64]],None,None]:
        """Gets all decompositions of a root"""
        if(rootToDecompose is not np.array):
            rootToDecompose = np.array(rootToDecompose)
        real_filter = lambda x: True
        left_mono_filter = lambda x: True
        right_mono_filter = lambda x: True
        if realonly:
            real_filter = lambda left_root: (not self.is_imaginary_height(sum(left_root)) and not self.is_imaginary_height(sum(rootToDecompose) - sum(left_root)))
        if left_mono != 0:
            left_mono_filter = lambda left_root: (self.get_monotonicity(left_root) == left_mono)
        if right_mono != 0:
            right_mono_filter = lambda left_root: (self.get_monotonicity(rootToDecompose - left_root) == right_mono)
        deltaSum = self.deltaHeight
        deltaIndex = 0
        possible_filter = np.repeat(True,len(self.baseRoots))
        
        while(deltaIndex*deltaSum < sum(rootToDecompose)):
            for i in range(len(self.baseRoots)):
                if(not possible_filter[i]):
                    continue
                left_root = self.baseRoots[i]
                potential_root = rootToDecompose - (left_root + deltaIndex * self.delta)

                if(deltaIndex == 0 and not self.contains_root(potential_root)):
                    possible_filter[i] = False
                    continue
                if(not (chain_filter(rootToDecompose,left_root) and real_filter(left_root) and left_mono_filter(left_root) and right_mono_filter(left_root))):
                    continue
                if(sum(left_root) + deltaSum*deltaIndex >= sum(rootToDecompose)):
                    continue
                potential_root = rootToDecompose - (left_root + deltaIndex * self.delta)
                if(np.any(potential_root < 0)):
                    continue
                potential_root = potential_root - self.delta*((sum(potential_root)-1)//deltaSum)
                for bw in self.baseRoots:
                    if(np.all(potential_root == bw)):
                        yield (left_root+deltaIndex*self.delta,rootToDecompose-left_root-deltaIndex*self.delta)
            deltaIndex+= 1
    def mod_delta(self,root) -> tuple[npt.NDArray[np.int64],int]:
        deltamult = (sum(root) - 1)//(self.deltaHeight)
        modroot = root - deltamult*self.delta
        return (modroot,deltamult)
    
    @staticmethod
    def A_delta(n:int) -> np.ndarray:
        return np.ones(n+1,dtype=int)
    @staticmethod
    def B_delta(n:int) -> np.ndarray:
        arr = np.repeat(2,n+1)
        arr[0] = 1
        arr[1] = 1
        return arr
    @staticmethod
    def C_delta(n:int) -> np.ndarray:
        delta = np.repeat(2,n+1)
        delta[0] = 1
        delta[-1] = 1
        return delta
    @staticmethod
    def D_delta(n:int) -> np.ndarray:
        delta = np.repeat(2,n+1)
        delta[0] =1
        delta[-1] = 1
        delta[-2] = 1
        delta[1] = 1
        return delta
    @staticmethod
    def E_delta(n:int) -> np.ndarray:
        if(n == 6):
            return np.array([1,1,2,3,2,1,2],dtype=int)
        if(n == 7):
            return np.array([1,2,3,4,3,2,1,2],dtype=int)
        if(n == 8):
            return np.array([1,2,3,4,5,6,4,2,3],dtype=int)
        raise ValueError("n must be 6,7,8")
    @staticmethod
    def F_delta() -> np.ndarray:
        return np.array([1,2,3,4,2],dtype=int)
    @staticmethod
    def G_delta() -> np.ndarray:
        return np.array([1,2,3],dtype=int)
    @staticmethod
    def basis_vector_norm2(t:str, n:int) -> np.ndarray:
        """Calculates the length squared of the root vectors"""
        t = t.upper()
        if(n<= 0):
            raise ValueError("n must be positive")
        values = np.zeros(n,dtype=int)
        if(t == 'A'):
            for i in range(len(values)):
                values[i] = 2
            return values
        elif(t == 'B'):
            for i in range(len(values)-1):
                values[i] = 2
            values[-1] = 1
            return values
        elif( t== 'C'):
            for i in range(len(values)-1):
                values[i] = 2
            values[-1] = 4
            return values
        elif(t == 'D'):
            for i in range(len(values)):
                values[i] = 2
            return values
        elif(t == 'E'):
            if(n > 5 and n < 9):
                for i in range(len(values)):
                    values[i] = 2
                return values
            else:
                raise ValueError("Invaid n for Type E")
        elif(t == 'F'):
            if(n == 4):
                values[0] = 2
                values[1] = 2
                values[2] = 1
                values[3] = 1
                return values
            else:
                raise ValueError("Invalid n for Type F")
        elif(t == 'G'):
            if(n == 2):
                values[0] = 3
                values[1] = 1
                return values
            else:
                raise ValueError("Invalid n for Type G")
        raise ValueError("Invalid Type")
    def get_sym_matrix(self):
        """Returns the symmetric cartan matrix"""
        diag = np.zeros((self.n,self.n),dtype=int)
        for i in range(self.n):
            diag[i,i] = self.vectors_norm2[i]
        return diag @ self.cartan_matrix
    @staticmethod
    def print_format(words, formatfunc):
        """prints words given a format"""
        for word in words:
            print(formatfunc(word))
    def to_chunk_format(self,parseWord:word) -> list:
        """returns word in terms of SL_i(\\delta)
        
        The first number of the tuple represents i and the second,
        the number of times it occurs in a row
        Want to fix to instead of a string it retuns a list of word objects with delta parts
        """
        retarr = []
        deltaWords = self.__get_words(self.delta)
        stack = []
        for letter in parseWord.string:
            stack.append(letter)
            if(len(stack) >= self.deltaHeight):
                for i in range(len(deltaWords)):
                    deltaWord = deltaWords[i]
                    if(word.letter_list_cmp(deltaWord.string,stack[-self.deltaHeight:]) == 0):
                        string = ""
                        for stackLetter in stack[:-self.deltaHeight]:
                            string+=str(stackLetter)
                        if(string != ""):
                            retarr.append(string)
                        if(len(retarr) > 0 and type(retarr[-1]) is list and retarr[-1][0] == i+1):
                            retarr[-1][1]+=1
                        else:
                            retarr.append([i+1,1])
                        stack = []
                        break
        string=""
        for j in range(len(stack)):
            string+=str(stack[j])
        if(len(string) > 0): 
            retarr.append(string)
        return retarr
    def parse_to_block_format(self,parseWord,include_flipped=False) ->parseblockchain:
        parsed_arr = []
        deltaWords = self.__get_words(self.delta)
        stack = []
        stackweight = np.zeros(self.n+1,dtype=int)
        for letter in parseWord:
            stack.append(letter)
            stackweight[letter.rootIndex] += 1
            if(len(stack) >= self.deltaHeight):
                if(len(stack) > self.deltaHeight):
                    stackweight[stack[-(self.deltaHeight+1)].rootIndex] -= 1
                if(np.all(stackweight == self.delta)):
                    for i in range(len(deltaWords)):
                        deltaWord = deltaWords[i]
                        flag = False
                        upper = self.deltaHeight
                        if( not include_flipped):
                            upper = 1
                        for j in range(upper):
                            if(stack[-self.deltaHeight] == deltaWord[j]):
                                flippedWord = list(deltaWord[j:]) + list(deltaWord[:j])
                                if(word.letter_list_cmp(flippedWord,stack[-self.deltaHeight:]) == 0):
                                    if(len(stack) > self.deltaHeight):
                                        parsed_arr.append(parseblock(stack[:-self.deltaHeight],'word'))
                                    if(len(parsed_arr) > 0 and parsed_arr[-1].get_type() == 'pim' and parsed_arr[-1].get_index() == i+1 and parsed_arr[-1].get_perm_index() == j):
                                        parsed_arr[-1].increment_repeat()
                                    elif(len(parsed_arr) > 0 and parsed_arr[-1].get_type() == 'im' and parsed_arr[-1].get_index() == i+1 and j == 0):
                                        parsed_arr[-1].increment_repeat()
                                    else:
                                        if(j == 0):
                                            parsed_arr.append(parseblock(deltaWord.string,'im',i+1,perm_index=j))
                                        else:
                                            parsed_arr.append(parseblock(deltaWord.string,'pim',i+1,perm_index=j))
                                    stack = []
                                    stackweight[:] = 0
                                    flag = True
                                    break
                        if(flag):
                            break
        if(len(stack) > 0): 
            parsed_arr.append(parseblock(stack,'word'))
        return parseblockchain(parsed_arr)
    @staticmethod
    def get_cartan_matrix(type:str,n:int) -> np.ndarray:
        """returns the cartan matrix for a give type and n"""
        if(n <= 0):
            raise ValueError("Invalid Parameters")
        type=type.upper()
        if(type == 'A'):
            mat = 2*np.eye(n,dtype=int)
            for i in range(0,n-1):
                mat[i][i+1] = -1
                mat[i+1][i] = -1
            return mat
        elif(type == 'B'):
            mat = 2*np.eye(n,dtype=int)
            for i in range(0,n-2):
                mat[i][i+1] = -1
                mat[i+1][i] = -1
            mat[-2][-1] = -1
            mat[-1][-2] = -2
            return mat
        elif(type == 'C'):
            mat = 2*np.eye(n,dtype=int)
            for i in range(0,n-2):
                mat[i][i+1] = -1
                mat[i+1][i] = -1
            mat[-1][-2] = -1
            mat[-2][-1] = -2
            return mat
        elif(type == 'D'):
            mat = 2*np.eye(n,dtype=int)
            for i in range(0,n-2):
                mat[i][i+1] = -1
                mat[i+1][i] = -1
            mat[-1][-3] = -1
            mat[-3][-1] = -1
            return mat
        elif(type == 'E'):
            if(n >= 6 and n <= 8):
                mat = 2*np.eye(n,dtype=int)
                for i in range(0,n-2):
                    mat[i][i+1] = -1
                    mat[i+1][i] = -1 
                if(n == 6):
                    mat[5][2] = -1
                    mat[2][5] = -1
                elif(n == 7):
                    mat[6][2] = -1
                    mat[2][6] = -1
                else: 
                    mat[4][7] = -1
                    mat[7][4] = -1
                return mat
        elif(type == 'F'):
            if(n == 4):
                mat = 2*np.eye(n,dtype=int)
                for i in range(0,n-1):
                    mat[i][i+1] = -1
                    mat[i+1][i] = -1
                mat[2][1] = -2
                return mat
        elif(type == 'G'):
            if(n == 2):
                return np.array([[2,-1],[-3,2]], dtype=int)
        raise ValueError("Invalid parameters")
    def get_roots_with_decomp_containing_root(self,root):
        return_list=[]
        for i in self.baseRoots[:-1]:
            if self.contains_root(self.delta + i-root):
                return_list.append(i)
        return return_list
    def get_min_right_factor(self,root):
        minword = self._maxWord
        for l,r in self.get_decompositions(root):
            if(self.is_imaginary_height(sum(l)) or self.is_imaginary_height(sum(r))):
                if(self.is_imaginary_height(sum(l))):
                    imweight = l
                    realword = self.SL(r)[0]
                else:
                    imweight = r
                    realword = self.SL(r)[0]
                for imword in self.SL(imweight):
                    if(self.split_e_bracket(imword.hs,realword)):
                        if(word.letter_list_cmp(imword.string,realword.string) > 0):
                            if(word.letter_list_cmp(imword.string,minword.string) < 0):
                                minword = imword
                        else:
                            if(word.letter_list_cmp(realword.string,minword.string) < 0):
                                minword = realword
                        break
            else:
                lword:word = self.SL(l)[0]
                rword:word = self.SL(r)[0]
                if(word.letter_list_cmp(lword.string,rword.string) >= 0):
                    continue
                if(word.letter_list_cmp(rword.string,minword.string) < 0):
                    minword = rword
        return minword
    @staticmethod
    def __count_chain(parsed_delta_format):
        count = 0
        for i in parsed_delta_format:
            if(not isinstance(i,str)):
                count += 1
        return count
        
    def periodicity(self, simpleRoot,slIndex:int = 0,kdelta:int = 2) -> int:
        """Returns the periodicity of a simple root in a rootsystem
        
        slIndex -- used in imaginary words
        kdelta -- the min height to look at
        """
        self.generate_up_to_delta(kdelta)
        while True:
            chain = self.get_chain(simpleRoot)
            topchain = rootSystem.__count_chain(self.to_chunk_format(chain[-1]))
            secondchain = rootSystem.__count_chain(self.to_chunk_format(chain[-2]))
            if(topchain == 0 or secondchain == 0):
                self.generate_up_to_delta((chain[-1].height // self.deltaHeight) + 2)
                continue
            if(topchain == secondchain):
                return topchain
            self.generate_up_to_delta((chain[-1].height // self.deltaHeight) + 2)
            
    def roots_with_periodicity_n(self,n=1):
        roots = []
        for i in self.baseRoots[:-1]:
            if self.periodicity(i) == n:
                roots.append(i)
        return roots
            
    def generate_up_to_height(self,height:int):
        """Generate all words in the rootsystem upto a certain height"""
        k=0
        while True:
            for base in self.baseRoots:
                root = base + k*self.delta
                if(sum(root) > height):
                    return
                if len(self.__get_words(root)) == 0:
                    self.__gen_word(root)
            k += 1
    def generate_up_to_delta(self,k:int):
        """Generates all words in the rootsytsem upto a certain k\\delta"""
        if(self.deltaGenned >= k):
            return
        self.generate_up_to_height(self.deltaHeight*k)
    def contains_root(self,root):
        """Check if a root in is the rootsystem"""
        if(len(root) != self.n+1):
            return False
        root = np.array(root,dtype=int)
        mod_root = self.mod_delta(root)[0]
        return mod_root.tobytes() in self.__baseRoot_set
    def letter_list_to_root(self,letterList):
        """Returns a list of letters to vector form"""
        arr = np.zeros(self.n + 1,dtype=int)
        for l in letterList:
            arr[l.rootIndex] += 1
        return arr
    def __imaginary_convex_set(self,root):
        word = self.SL(root)[0]
        imwords = self.SL(self.delta)
        base_root = (root-self.delta*root[0])[1:]
        arr = []
        spanset = np.zeros((self.n+1,self.n),dtype=int)
        spanset[-1] = base_root
        i=0
        flag= False
        for w in imwords:
            if(flag or self.split_e_bracket(w.hs,word)): 
                arr.append(i+1)
                flag = True
            spanset[i] = w.hs
            if(flag and np.linalg.matrix_rank(spanset) <= i+1):
                return arr
            i+=1
        return arr
    def m_k(self,root):
        if(not self.__m_k_dict):
            self.__gen_m_k_M_k_dict()
        return self.__m_k_dict[self.mod_delta(root)[0].tobytes()]
    def M_k(self,root):
        if(not self.__M_k_dict):
            self.__gen_m_k_M_k_dict()
        return self.__M_k_dict[self.mod_delta(root)[0].tobytes()]
    def M_prime_k(self,root):
        if(not self.__M_prime_k_dict):
            self.__gen_M_prime_dict()
        return self.__M_prime_k_dict[self.old_to_new_basis(root).tobytes()]
    def y_i(self,index):
        if(self.__y_i.flags.writeable):
            self.__gen_y_i()
        return self.__y_i[index-1]
    def u_i(self,root,i=0) -> npt.NDArray[np.int64]:
        if(not self.__u_i_dict):
            self.__gen_u_i_dict()
        if i == 0:
            i = self.M_prime_k(root)
        new_basis = self.old_to_new_basis(root)
        if(self.__u_i_dict.get(new_basis.tobytes()) is None):
            raise BaseException("Invalid root entered")
        result = self.__u_i_dict[new_basis.tobytes()][i]
        return result
    def l_i(self,root,i=0) -> npt.NDArray[np.int64]:
        if(not self.__l_i_dict):
            self.__gen_l_i_dict()
        if i == 0:
            i = self.m_k(root)
        new_basis = self.old_to_new_basis(root)
        if(self.__l_i_dict.get(new_basis.tobytes()) is None):
            raise BaseException("Invalid root entered")
        result = self.__l_i_dict[new_basis.tobytes()][i]
        return result           

    def max_u_i(self):
        self.generate_up_to_delta(1)
        m = 0
        for i in self.decreasing_chains():
            u = self.u_i(i)
            if(u is not None):
                if sum(u) > m:
                    m = sum(u)
        return 1 + (m//self.deltaHeight)
    
    def max_l_i(self):
        self.generate_up_to_delta(1)
        m = 0
        for i in self.increasing_chains():
            l = self.l_i(i)
            if(l is not None):
                if sum(l) > m:
                    m = sum(l)
        return 1 + (m//self.deltaHeight)
    
    def s(self,root):
        if not self.__s_dict:
            self.__gen_s_dict()
        chain = self.old_to_new_basis(root)
        return self.__s_dict[chain.tobytes()]
    def c(self,root):
        chain = self.old_to_new_basis(root)
        return abs(chain[self.m_k(root)-1])

    def get_sdcs(self) -> list[npt.NDArray[np.int64]]:
        dec_chains = self.decreasing_chains()
        l = []
        for i in dec_chains:
            flag = True
            for j in self.get_decompositions(i):
                if self.get_monotonicity(j[0]) == self.get_monotonicity(j[1]) == -1:
                    flag = False
                    break
            if(flag):
                l.append(i)
        return l
    
    def is_weakly_decreasing(self,root):
        base = self.mod_delta(root)[0]
        for i in self.get_decompositions(base + self.delta):
            s0 = sum(i[0])
            s1 = sum(i[1])
            if self.is_imaginary_height(s0) or self.is_imaginary_height(s1):
                continue
            if self.get_monotonicity(i[0]) != self.get_monotonicity(i[1]):
                continue
            if s0 < self.deltaHeight and s1 < self.deltaHeight:
                return False
        return True
        
    @staticmethod
    def W_set_compare(element1,element2):
        if(word.letter_list_cmp(element1[0] + element1[1],
                                element2[0] + element2[1]) == 0):
            return len(element1[0]) - len(element2[0])
        return -word.letter_list_cmp(element1[0] + element1[1],
                                element2[0] + element2[1])
            
    def get_W_set(self,k=1):
        decomps = self.get_decompositions(self.delta*k)
        unsortedW = []
        for d in decomps:
            for i in self.SL(d[0]):
                for j in self.SL(d[1]):
                    if i < j:
                        unsortedW.append((i,j))
        return sorted(unsortedW,key=cmp_to_key(rootSystem.W_set_compare))
    def text_W_set(self,k=1):
        w_set = self.get_W_set(k)
        return [(i[0].no_commas(),i[1].no_commas()) for i in w_set]
            
    def max_im_word(self,root,k=1) -> word:
        word = self.SL(root)[0]
        imwords = self.SL(self.delta * k)
        for w in imwords:
            if(self.split_e_bracket(w.hs,word)):
                return w
        raise(Exception())
    def max_flipped_im_word(self,root,k=1):
        word = self.SL(root)[0]
        imwords = self.SL(self.delta * k)
        maxflip = self.minWord
        for w in imwords:
            if(not self.split_e_bracket(w.hs,word)):
                continue
            if(self.costfac(w)[1] > maxflip):
                maxflip = w
        return maxflip
    def chain_graph(self,increasing=True):
        if(increasing):
            reduced_set = [self.mod_delta(i)[0] for i in self.increasing_chains()]
        else:
            reduced_set = [self.mod_delta(i)[0] for i in self.decreasing_chains()]
        G = networkx.DiGraph()
        G.add_nodes_from([tuple(i) for i in reduced_set])
        for i in reduced_set:
            for j in reduced_set:
                r = self.mod_delta(i+j)[0]
                for k in reduced_set:
                    if np.all(r == k):
                        G.add_edge(tuple(i),tuple(k))
                        break
        return G
    def __gen_irr_chains(self):
        G = self.chain_graph()
        topological_order = list(networkx.topological_sort(G))
        
        # Identify nodes at the same level in topological order
        levels = {}
        for node in topological_order:
            predecessors = set(G.predecessors(node))
            if not predecessors:
                level = 0
            else:
                level = max(levels[p] for p in predecessors) + 1
            levels[node] = level
        
        # Group nodes by level
        nodes_by_level = {}
        for node, level in levels.items():
            if level not in nodes_by_level:
                nodes_by_level[level] = []
            nodes_by_level[level].append(node)
        irr_chains = list(nodes_by_level.values())[0]
        func = lambda x: self.m_k(x)
        irr_chains.sort(key=func)
        self.__irr_chains = np.asarray(irr_chains,dtype=int)
        self.__irr_chains.flags.writeable = False
        func = lambda x: (x - self.delta*x[0])[1:]
        converted_irr_chains = np.apply_along_axis(func,1,self.__irr_chains).T
        self.__matrix_new_to_old_basis = converted_irr_chains
        self.__matrix_new_to_old_basis.flags.writeable = False
        self.__matrix_old_to_new_basis = np.array(np.rint(np.linalg.inv(converted_irr_chains)),dtype=np.int64)
        self.__matrix_old_to_new_basis.flags.writeable = False

    def irr_chains(self,increasing=True) -> np.ndarray:
        
        """
            Returns the increasing or decreasing irreduciable chains for a given rootSystem object.
            
            The order in which they are returned are in decreasing order of m_1(\\cdot)
        """
        if(len(self.__irr_chains) == 0):
            self.__gen_irr_chains()
        if increasing:
            return self.__irr_chains
        else:
            return self.delta - self.__irr_chains
    def conj_periodicity(self):
        M_dict = dict()
        periodicity_dict = dict()
        M_sub_dict = dict()
        for i in self.baseRoots[:-1]:
            if(self.get_monotonicity(i) > 0):
                M_dict[tuple(i)] = self.m_k(i)
            else:
                M_dict[tuple(i)] = self.M_k(i)
            periodicity_dict[tuple(i)] = -1
            M_sub_dict[tuple(i)] = dict()
        for isinc in [True,False]:
            graph = self.chain_graph(isinc)
            for node in networkx.topological_sort(graph):
                max_periodicity = 1
                for decomp in self.get_decompositions(self.delta + node):
                    if self.is_imaginary_height(sum(decomp[0])) or self.is_imaginary_height(sum(decomp[1])):
                        continue
                    if(self.get_monotonicity(decomp[0]) == self.get_monotonicity(decomp[1])):
                        d1 = self.mod_delta(decomp[0])[0]
                        d2 = self.mod_delta(decomp[1])[0]
                        for k in M_sub_dict[tuple(d1)].keys():
                            if k not in M_sub_dict[tuple(d2)]:
                                continue
                            if max_periodicity < M_sub_dict[tuple(d1)][k] + M_sub_dict[tuple(d2)][k]:
                                max_periodicity = M_sub_dict[tuple(d1)][k] + M_sub_dict[tuple(d2)][k]
                            M_sub_dict[node][k] = M_sub_dict[tuple(d1)][k] + M_sub_dict[tuple(d2)][k]
                if max_periodicity == 1:
                    M_sub_dict[node][M_dict[node]] = 1 
                periodicity_dict[node] = max_periodicity
        return periodicity_dict
    def verify_periodicity(self):
        conj_periodicities = self.conj_periodicity()
        for i in self.baseRoots[:-1]:
            periodity = self.periodicity(i)
            if(conj_periodicities[tuple(i)] != periodity):
                yield f"Conj: {conj_periodicities[tuple(i)]}, Actual: {periodity}"
    def im_word_list(self):
        ul = list(set([self.SL(i)[0] + self.SL(self.delta - i)[0] for i in self.increasing_chains()])) 
        ul.sort(reverse=True)
        return list(filter(
            lambda x: 
                x.cost_fac()[0] == self.SL(x.cost_fac()[0].degree)[0] and
                x.cost_fac()[1] == self.SL(x.cost_fac()[1].degree)[0]
            , ul))
    def old_to_new_basis(self,chain) -> npt.NDArray[np.int64]:
        if(len(self.__irr_chains) == 0):
            self.__gen_irr_chains()
        chain = self.mod_delta(chain)[0]
        converted = (chain - self.delta * chain[0])[1:]
        return self.__matrix_old_to_new_basis @ converted
    def new_to_old_basis(self,chain) -> np.ndarray:
        if(len(self.__irr_chains) == 0):
            self.__gen_irr_chains()
        res = self.__matrix_new_to_old_basis @ chain
        if min(res) < 0:
            return self.delta - np.insert(res,0,0)
        else:
            return np.insert(res,0,0)
    def parse_decreasing_chunks(self,l,preflen):
        arr = []
        lptr = preflen
        rptr = preflen+1
        deg = np.zeros(self.n+1,dtype=int)
        for rptr in range(preflen + 1,len(l) +1):
            deg[l[rptr-1].rootIndex] += 1
            if(self.contains_root(deg) and word.letter_list_cmp(l[lptr:rptr],self.SL(deg)[0]) == 0
                and self.get_monotonicity(deg) == -1):
                arr.append(self.SL(deg)[0])
                lptr = rptr
                deg = np.zeros(self.n+1,dtype=int)
        return arr
        
    def sdc_decomp(self,root) -> npt.NDArray[np.int64]:
        root = np.array(root,dtype=int)
        if(not root.tobytes() in self.__sdc_decomp_dict):
            sdcs = self.get_sdcs()
            arr = np.zeros(len(sdcs),dtype=np.int64)
            for i in range(len(sdcs)):
                if(np.all(sdcs[i] == root)):
                    arr[i] = 1
                    self.__sdc_decomp_dict[root.tobytes()] = arr
                    return arr
            for decomp in self.get_decompositions(root):
                if self.get_monotonicity(decomp[0]) == self.get_monotonicity(decomp[1]) == -1:
                    arr = self.sdc_decomp(decomp[0]) + self.sdc_decomp(decomp[1])
                    self.__sdc_decomp_dict[root.tobytes()] = arr
                    return arr 
            return arr
        return self.__sdc_decomp_dict[root.tobytes()]
// Viseme mapping table for English phonemes
// Based on the standard viseme set used in many animation systems
const VISEME_MAP = {
  // Vowels
  'AA': 'ah',   // "odd", "father"
  'AE': 'ah',   // "at", "fast"
  'AH': 'ah',   // "hut", "but"
  'AO': 'oh',   // "ought", "dog"
  'AW': 'ah',   // "cow", "how"
  'AY': 'ah',   // "hide", "prize"
  'EH': 'eh',   // "red", "end"
  'ER': 'er',   // "hurt", "bird"
  'EY': 'eh',   // "say", "day"
  'IH': 'ih',   // "it", "big"
  'IY': 'ih',   // "eat", "see"
  'OW': 'oh',   // "oat", "show"
  'OY': 'oh',   // "toy", "boy"
  'UH': 'uh',   // "hood", "should"
  'UW': 'uh',   // "two", "you"
  
  // Consonants
  'B': 'p',     // "be", "big"
  'CH': 'ch',   // "cheese", "church"
  'D': 't',     // "dee", "dog"
  'DH': 'th',   // "thee", "this"
  'F': 'f',     // "fee", "fast"
  'G': 'k',     // "green", "go"
  'HH': 'k',    // "he", "hello"
  'JH': 'ch',   // "gee", "jump"
  'K': 'k',     // "key", "cat"
  'L': 'l',     // "lee", "like"
  'M': 'p',     // "me", "mom"
  'N': 't',     // "knee", "no"
  'NG': 'k',    // "ping", "sing"
  'P': 'p',     // "pee", "pop"
  'R': 'r',     // "read", "red"
  'S': 's',     // "sea", "see"
  'SH': 'sh',   // "she", "show"
  'T': 't',     // "tea", "talk"
  'TH': 'th',   // "theta", "think"
  'V': 'f',     // "vee", "very"
  'W': 'w',     // "we", "way"
  'Y': 'ih',    // "yield", "yes"
  'Z': 's',     // "zee", "zoo"
  'ZH': 'sh',   // "seizure", "vision"
  
  // Special
  'sil': 'sil', // silence
  'sp': 'sil'   // short pause
};
// Common viseme set for animation
const VISEME_SET = [
  'sil', // silence/neutral
  'p',   // p, b, m
  'f',   // f, v
  'th',  // th
  't',   // t, d, n
  'k',   // k, g, ng, h
  'ch',  // ch, j, sh, zh
  's',   // s, z
  'r',   // r
  'l',   // l
  'w',   // w
  'ih',  // ih, iy, y
  'eh',  // eh, ey
  'ah',  // aa, ae, ah, ay, aw
  'oh',  // ao, ow, oy
  'uh',  // uh, uw
  'er'   // er
];

// Map of common word beginnings to their phonetic representation
const COMMON_WORD_PHONEMES = {
  // [Dictionary of words to phonemes - keeping the existing entries]
  'hello': ['HH', 'EH', 'L', 'OW'],
  'hi': ['HH', 'AY'],
  'the': ['DH', 'AH'],
  'and': ['AE', 'N', 'D'],
  'to': ['T', 'UW'],
  'a': ['AH'],
  'i': ['AY'],
  'you': ['Y', 'UW'],
  'is': ['IH', 'Z'],
  'in': ['IH', 'N'],
  'that': ['DH', 'AE', 'T'],
  'it': ['IH', 'T'],
  'for': ['F', 'AO', 'R'],
  'on': ['AA', 'N'],
  'are': ['AA', 'R'],
  'as': ['AE', 'Z'],
  'with': ['W', 'IH', 'TH'],
  'they': ['DH', 'EY'],
  'be': ['B', 'IY'],
  'at': ['AE', 'T'],
  'this': ['DH', 'IH', 'S'],
  'have': ['HH', 'AE', 'V'],
  'from': ['F', 'R', 'AH', 'M'],
  'or': ['AO', 'R'],
  'by': ['B', 'AY'],
  'one': ['W', 'AH', 'N'],
  'had': ['HH', 'AE', 'D'],
  'not': ['N', 'AA', 'T'],
  'but': ['B', 'AH', 'T'],
  'what': ['W', 'AH', 'T'],
  'all': ['AO', 'L'],
  'were': ['W', 'ER'],
  'we': ['W', 'IY'],
  'when': ['W', 'EH', 'N'],
  'your': ['Y', 'AO', 'R'],
  'can': ['K', 'AE', 'N'],
  'said': ['S', 'EH', 'D'],
  'there': ['DH', 'EH', 'R'],
  'use': ['Y', 'UW', 'Z'],
  'an': ['AE', 'N'],
  'each': ['IY', 'CH'],
  'which': ['W', 'IH', 'CH'],
  'she': ['SH', 'IY'],
  'do': ['D', 'UW'],
  'how': ['HH', 'AW'],
  'their': ['DH', 'EH', 'R'],
  'if': ['IH', 'F'],
  'will': ['W', 'IH', 'L'],
  'up': ['AH', 'P'],
  'other': ['AH', 'DH', 'ER'],
  'about': ['AH', 'B', 'AW', 'T'],
  'out': ['AW', 'T'],
  'many': ['M', 'EH', 'N', 'IY'],
  'then': ['DH', 'EH', 'N'],
  'them': ['DH', 'EH', 'M'],
  'some': ['S', 'AH', 'M'],
  'so': ['S', 'OW'],
  'would': ['W', 'UH', 'D'],
  'make': ['M', 'EY', 'K'],
  'like': ['L', 'AY', 'K'],
  'time': ['T', 'AY', 'M'],
  'no': ['N', 'OW'],
  'just': ['JH', 'AH', 'S', 'T'],
  'him': ['HH', 'IH', 'M'],
  'know': ['N', 'OW'],
  'take': ['T', 'EY', 'K'],
  'people': ['P', 'IY', 'P', 'AH', 'L'],
  'into': ['IH', 'N', 'T', 'UW'],
  'year': ['Y', 'IH', 'R'],
  'my': ['M', 'AY'],
  'good': ['G', 'UH', 'D'],
  'see': ['S', 'IY'],
  'me': ['M', 'IY'],
  'now': ['N', 'AW'],
  // Financial terms (since the assistant is a banker)
  'money': ['M', 'AH', 'N', 'IY'],
  'bank': ['B', 'AE', 'NG', 'K'],
  'invest': ['IH', 'N', 'V', 'EH', 'S', 'T'],
  'finance': ['F', 'AY', 'N', 'AE', 'N', 'S'],
  'account': ['AH', 'K', 'AW', 'N', 'T'],
  'budget': ['B', 'AH', 'JH', 'AH', 'T'],
  'credit': ['K', 'R', 'EH', 'D', 'IH', 'T'],
  'debit': ['D', 'EH', 'B', 'IH', 'T'],
  'loan': ['L', 'OW', 'N'],
  'mortgage': ['M', 'AO', 'R', 'G', 'IH', 'JH'],
  'tax': ['T', 'AE', 'K', 'S'],
  'interest': ['IH', 'N', 'T', 'EH', 'R', 'EH', 'S', 'T'],
  'rate': ['R', 'EY', 'T'],
  'portfolio': ['P', 'AO', 'R', 'T', 'F', 'OW', 'L', 'IY', 'OW'],
  'risk': ['R', 'IH', 'S', 'K'],
  'stock': ['S', 'T', 'AA', 'K'],
  'bond': ['B', 'AA', 'N', 'D'],
  'fund': ['F', 'AH', 'N', 'D'],
  'asset': ['AE', 'S', 'EH', 'T'],
  'liability': ['L', 'AY', 'AH', 'B', 'IH', 'L', 'IH', 'T', 'IY'],
  'market': ['M', 'AA', 'R', 'K', 'IH', 'T'],
  'financial': ['F', 'AY', 'N', 'AE', 'N', 'SH', 'AH', 'L'],
  'advisor': ['AE', 'D', 'V', 'AY', 'Z', 'ER'],
  'save': ['S', 'EY', 'V'],
  'wealth': ['W', 'EH', 'L', 'TH'],
  'income': ['IH', 'N', 'K', 'AH', 'M'],
  'expense': ['IH', 'K', 'S', 'P', 'EH', 'N', 'S'],
  'dividend': ['D', 'IH', 'V', 'IH', 'D', 'EH', 'N', 'D'],
  'capital': ['K', 'AE', 'P', 'IH', 'T', 'AH', 'L'],
  'gain': ['G', 'EY', 'N'],
  'loss': ['L', 'AO', 'S'],
  'retirement': ['R', 'IH', 'T', 'AY', 'ER', 'M', 'AH', 'N', 'T'],
  'insurance': ['IH', 'N', 'SH', 'UH', 'R', 'AH', 'N', 'S'],
  'security': ['S', 'IH', 'K', 'Y', 'UH', 'R', 'IH', 'T', 'IY'],
  'payment': ['P', 'EY', 'M', 'AH', 'N', 'T'],
  'investment': ['IH', 'N', 'V', 'EH', 'S', 'T', 'M', 'AH', 'N', 'T'],
  'equity': ['EH', 'K', 'W', 'IH', 'T', 'IY'],
  'debt': ['D', 'EH', 'T'],
  'fee': ['F', 'IY'],
  'swiss': ['S', 'W', 'IH', 'S'],
  'sophia': ['S', 'OW', 'F', 'IY', 'AH'],
  'robot': ['R', 'OW', 'B', 'AA', 'T'],
  'bulls': ['B', 'UH', 'L', 'Z']
};

// Common punctuation that indicates pauses
const PAUSE_PUNCTUATION = ['.', ',', ';', ':', '!', '?'];

class VisemeGenerator {
  constructor() {
    // Last processed text to avoid reprocessing the same text
    this.lastProcessedText = '';
    // Current viseme sequence
    this.currentVisemeSequence = [];
    // Buffer for incomplete words
    this.wordBuffer = '';
    // Last emitted viseme to avoid repeating the same viseme
    this.lastEmittedViseme = 'sil';
    // Callbacks
    this.onVisemeChange = null;
    // Timing parameters - adjusted for more natural speaking
    this.visemeDuration = 80; // ms per viseme (faster for more responsive feel)
    // Track if we're currently speaking
    this.isSpeaking = false;
    // Timer for viseme transitions
    this.visemeTimer = null;
    // For tracking timestamps to prevent viseme stuttering
    this.lastVisemeTime = 0;
    // Minimum time between viseme changes
    this.minVisemeInterval = 40; // ms
    // Track viseme transition history to prevent rapid back-and-forth
    this.recentVisemes = [];
    // Maximum length of recent visemes history
    this.maxRecentVisemes = 5;
    // Debounce timer for ending speech
    this.endSpeechTimer = null;
    // Viseme repeat prevention counter
    this.consecutiveRepeatCount = 0;
    // Maximum allowed consecutive repeats of the same viseme
    this.maxConsecutiveRepeats = 3;
    
    this.currentVisemeTarget = 'sil';
    this.currentVisemeValue = 'sil';
    this.transitionProgress = 1.0; // 1.0 means transition complete
    this.transitionDuration = 80; // ms for viseme transitions
    
    // Add intensity control for more realistic speech
    this.visemeIntensity = 0.8; // Adjustable intensity factor
    
    // Add stress pattern detection
    this.stressedSyllables = [];
    this.lastStressTime = 0;
    
    // Store last few visemes to reduce jitter
    this.recentVisemes = [];
  }
  
  // Modify updateViseme method to handle transitions
  updateViseme(viseme) {
    // Avoid unnecessary viseme changes (sil->sil)
    if (viseme === this.currentVisemeTarget && viseme === 'sil') return;
    
    // Store target viseme
    this.currentVisemeTarget = viseme;
    this.transitionProgress = 0.0;
    
    // Add stress pattern for certain phonemes
    if (['ah', 'oh', 'eh'].includes(viseme)) {
      const now = Date.now();
      if (now - this.lastStressTime > 300) { // Only stress every 300ms
        this.stressedSyllables.push(viseme);
        this.lastStressTime = now;
      }
    }
    
    // Store recent visemes to detect patterns
    this.recentVisemes.push(viseme);
    if (this.recentVisemes.length > 5) {
      this.recentVisemes.shift();
    }
  }
  
  // Add a new method to calculate current blended viseme
  processVisemeTransition(deltaTime) {
    // Update transition progress
    this.transitionProgress += deltaTime / this.transitionDuration;
    
    // Clamp transition progress
    this.transitionProgress = Math.min(1.0, this.transitionProgress);
    
    // When transition is complete, update current viseme
    if (this.transitionProgress >= 1.0) {
      this.currentVisemeValue = this.currentVisemeTarget;
    }
    
    // Return current viseme and interpolation factor
    return {
      fromViseme: this.currentVisemeValue,
      toViseme: this.currentVisemeTarget,
      factor: this.transitionProgress,
      isStressed: this.stressedSyllables.includes(this.currentVisemeTarget)
    };
  }
  
  // Update startVisemeEmission to include transitions
  startVisemeEmission() {
    if (this.visemeTimer) {
      clearInterval(this.visemeTimer);
    }
    
    let lastTime = Date.now();
    
    this.visemeTimer = setInterval(() => {
      const now = Date.now();
      const deltaTime = now - lastTime;
      lastTime = now;
      
      // Process transitions
      const transition = this.processVisemeTransition(deltaTime);
      
      if (this.currentVisemeSequence.length > 0 && transition.factor >= 1.0) {
        const nextViseme = this.currentVisemeSequence.shift();
        this.updateViseme(nextViseme);
      } else if (!this.isSpeaking && transition.factor >= 1.0) {
        // If we've run out of visemes and we're not speaking, go back to silence
        if (this.currentVisemeTarget !== 'sil') {
          this.updateViseme('sil');
        }
        
        if (this.currentVisemeTarget === 'sil' && transition.factor >= 1.0) {
          clearInterval(this.visemeTimer);
          this.visemeTimer = null;
        }
      }
      
      // Call the callback with transition information
      if (this.onVisemeChange) {
        this.onVisemeChange(transition);
      }
    }, 16); // ~60fps
  }
  
  // Add/update this method in VisemeGenerator class
processTextChunk(text, isFinal = false) {
  // If this is the exact same text we already processed, skip
  if (text === this.lastProcessedText && !isFinal) {
    return;
  }
  
  // Mark that we're speaking
  if (text.trim() !== '') {
    this.isSpeaking = true;
  } else if (isFinal) {
    this.isSpeaking = false;
  }
  
  // Find the new part of the text (the part we haven't processed yet)
  let newText = text;
  if (text.startsWith(this.lastProcessedText)) {
    newText = text.substring(this.lastProcessedText.length);
  } else {
    // Text has changed significantly, process from the beginning
  }
  
  // Update the last processed text
  this.lastProcessedText = text;
  
  // If there's new text to process
  if (newText.trim() !== '') {
    // Generate visemes for the new text
    const newVisemes = this.textToVisemes(newText);
    
    // Add to the current viseme sequence
    this.currentVisemeSequence = this.currentVisemeSequence.concat(newVisemes);
    
    // Start emitting visemes if we're not already
    if (!this.visemeTimer) {
      this.startVisemeEmission();
    }
  }
  
  // If this is the final text and we're speaking, add a closing silence
  if (isFinal && this.isSpeaking) {
    // Add a short delay before closing silence
    setTimeout(() => {
      this.currentVisemeSequence.push('sil');
      this.isSpeaking = false;
    }, 1000); // 1 second delay
  }
}

// Add a method to stop viseme emission
stopVisemeEmission() {
  if (this.visemeTimer) {
    clearInterval(this.visemeTimer);
    this.visemeTimer = null;
  }
  
  this.isSpeaking = false;
  this.currentVisemeSequence = [];
  this.lastEmittedViseme = 'sil';
  this.currentVisemeTarget = 'sil';
  this.currentVisemeValue = 'sil';
  this.transitionProgress = 1.0;
  
  if (this.onVisemeChange) {
    this.onVisemeChange('sil');
  }
}

// Add a method to get the viseme set
getVisemeSet() {
  return [...VISEME_SET];
}
  
  // Add method to improve text-to-viseme conversion using phoneme dictionaries
  // Update loadPhonemeDict method
  async loadPhonemeDict(language = 'en') {
    try {
      // Choose the appropriate dictionary based on language
      let dictUrl = './dict.json'; // English (CMU Dict) by default

      if (language === 'de') {
        dictUrl = './de.json';
      } else if (language === 'fr') {
        dictUrl = './fr.json';
      } else if (language === 'it') {
        dictUrl = './it.json';
      }

      try {
        const response = await fetch(dictUrl);
        if (!response.ok) {
          console.warn(`Could not load phoneme dictionary for ${language}: ${response.statusText}`);
          return false;
        }
        this.phonemeDict = await response.json();
        console.log(`Loaded phoneme dictionary for ${language} with ${Object.keys(this.phonemeDict).length} entries`);
        return true;
      } catch (error) {
        console.warn(`Failed to load phoneme dictionary: ${error.message}`);
        // Continue without the dictionary
        return false;
      }
    } catch (error) {
      console.warn(`Error in loadPhonemeDict: ${error.message}`);
      return false;
    }
  }
  
  // Enhance textToVisemes method to use the phoneme dictionary
  // Enhance textToVisemes method to use the phoneme dictionary
textToVisemes(text) {
  console.log("Processing text to visemes:", text);
  const visemes = [];
  const words = text.trim().toLowerCase().split(/\s+/);
  
  // Add initial silence
  visemes.push('sil');
  
  // Process each word
  for (const word of words) {
    if (word === '') continue;
    
    const cleanWord = word.replace(/[^a-z0-9']/g, '');
    let wordPhonemes = [];
    
    // Try to find the word in our phoneme dictionary
    if (COMMON_WORD_PHONEMES[cleanWord]) {
      // Use our built-in dictionary
      wordPhonemes = COMMON_WORD_PHONEMES[cleanWord];
      console.log(`Found word "${cleanWord}" in dictionary:`, wordPhonemes);
    } else {
      // Use approximation for unknown words
      console.log(`Approximating phonemes for unknown word: "${cleanWord}"`);
      wordPhonemes = this.approximatePhonemes(cleanWord);
    }
    
    // Convert phonemes to visemes
    let wordVisemes = wordPhonemes.map(phoneme => VISEME_MAP[phoneme] || 'sil');
    console.log(`Word "${cleanWord}" visemes:`, wordVisemes);
    
    // Apply coarticulation effects - blend neighboring visemes
    wordVisemes = this.applyCoarticulation(wordVisemes);
    
    // Add the processed visemes
    visemes.push(...wordVisemes);
    
    // Add a short pause between words (but don't add too many silences)
    if (visemes[visemes.length - 1] !== 'sil') {
      visemes.push('sil');
    }
  }
  
  // Ensure we end with silence
  if (visemes[visemes.length - 1] !== 'sil') {
    visemes.push('sil');
  }
  
  console.log("Final viseme sequence:", visemes);
  return visemes;
}

// Improved approximation for converting text to phonemes
approximatePhonemes(word) {
  const phonemes = [];
  const vowels = 'aeiou';
  let prevChar = '';
  
  for (let i = 0; i < word.length; i++) {
    const char = word[i];
    const nextChar = i < word.length - 1 ? word[i+1] : '';
    
    // Handle common digraphs and trigraphs
    if (i < word.length - 1) {
      // Check for digraphs
      const digraph = char + nextChar;
      
      if (digraph === 'th') {
        phonemes.push(nextChar === 'e' ? 'DH' : 'TH');
        i++;
        continue;
      } else if (digraph === 'ch') {
        phonemes.push('CH');
        i++;
        continue;
      } else if (digraph === 'sh') {
        phonemes.push('SH');
        i++;
        continue;
      } else if (digraph === 'ph') {
        phonemes.push('F');
        i++;
        continue;
      } else if (digraph === 'gh' && i > 0) {
        // Often silent or 'f' sound
        if (prevChar === 'u' || prevChar === 'o') {
          // Usually silent
          i++;
          continue;
        } else {
          phonemes.push('F');
          i++;
          continue;
        }
      } else if (digraph === 'wh') {
        phonemes.push('W');
        i++;
        continue;
      } else if (digraph === 'qu') {
        phonemes.push('K');
        phonemes.push('W');
        i++;
        continue;
      }
      
      // Check for common vowel digraphs
      if (vowels.includes(char) && vowels.includes(nextChar)) {
        if (digraph === 'ai' || digraph === 'ay') {
          phonemes.push('EY');
          i++;
          continue;
        } else if (digraph === 'ea') {
          phonemes.push('IY');
          i++;
          continue;
        } else if (digraph === 'ee') {
          phonemes.push('IY');
          i++;
          continue;
        } else if (digraph === 'oo') {
          phonemes.push('UW');
          i++;
          continue;
        } else if (digraph === 'ou' || digraph === 'ow') {
          phonemes.push('AW');
          i++;
          continue;
        } else if (digraph === 'oi' || digraph === 'oy') {
          phonemes.push('OY');
          i++;
          continue;
        }
      }
    }
    
    // Handle single characters
    if (vowels.includes(char)) {
      // Map vowels based on common patterns
      if (char === 'a') {
        // Different 'a' sounds based on context
        if (nextChar && !vowels.includes(nextChar) && nextChar !== 'r' && nextChar !== 'w') {
          phonemes.push('AE'); // like in 'cat'
        } else {
          phonemes.push('AA'); // like in 'father'
        }
      } else if (char === 'e') {
        if (i === word.length - 1) {
          // Silent 'e' at end of word often modifies previous vowel
          // We'll skip it
        } else {
          phonemes.push('EH'); // like in 'bed'
        }
      } else if (char === 'i') {
        phonemes.push('IH'); // like in 'bit'
      } else if (char === 'o') {
        phonemes.push('AA'); // like in 'hot'
      } else if (char === 'u') {
        phonemes.push('AH'); // like in 'but'
      }
    } else {
      // Consonants
      switch (char) {
        case 'b': phonemes.push('B'); break;
        case 'c': 
          if (nextChar && (nextChar === 'e' || nextChar === 'i' || nextChar === 'y')) {
            phonemes.push('S'); // 'soft c' like in 'city'
          } else {
            phonemes.push('K'); // 'hard c' like in 'cat'
          }
          break;
        case 'd': phonemes.push('D'); break;
        case 'f': phonemes.push('F'); break;
        case 'g':
          if (nextChar && (nextChar === 'e' || nextChar === 'i' || nextChar === 'y')) {
            phonemes.push('JH'); // 'soft g' like in 'gentle'
          } else {
            phonemes.push('G'); // 'hard g' like in 'go'
          }
          break;
        case 'h': phonemes.push('HH'); break;
        case 'j': phonemes.push('JH'); break;
        case 'k': phonemes.push('K'); break;
        case 'l': phonemes.push('L'); break;
        case 'm': phonemes.push('M'); break;
        case 'n': phonemes.push('N'); break;
        case 'p': phonemes.push('P'); break;
        case 'q': phonemes.push('K'); break; // Usually followed by 'u'
        case 'r': phonemes.push('R'); break;
        case 's': phonemes.push('S'); break;
        case 't': phonemes.push('T'); break;
        case 'v': phonemes.push('V'); break;
        case 'w': phonemes.push('W'); break;
        case 'x': 
          // 'x' is usually 'ks' or 'gz'
          phonemes.push('K');
          phonemes.push('S');
          break;
        case 'y':
          if (vowels.includes(nextChar)) {
            phonemes.push('Y'); // Consonant 'y' like in 'yes'
          } else {
            phonemes.push('IY'); // Vowel 'y' like in 'happy'
          }
          break;
        case 'z': phonemes.push('Z'); break;
        // Handle apostrophes for contractions
        case '\'': break; // Skip apostrophes
        // Skip other non-letter characters
        default: break;
      }
    }
    
    prevChar = char;
  }
  
  // If we couldn't determine any phonemes, use a generic one
  if (phonemes.length === 0) {
    phonemes.push('AH');
  }
  
  return phonemes;
}

// Improved coarticulation to make viseme transitions more natural
applyCoarticulation(visemes) {
  if (visemes.length <= 1) return visemes;
  
  const result = [...visemes];
  
  // Remove duplicate consecutive visemes
  for (let i = result.length - 1; i > 0; i--) {
    if (result[i] === result[i - 1]) {
      result.splice(i, 1);
    }
  }
  
  // Apply specific coarticulation rules
  for (let i = 1; i < result.length - 1; i++) {
    // Specific rule examples:
    // If we have t->ah->t sequence, blend them
    if (result[i-1] === 't' && result[i] === 'ah' && result[i+1] === 't') {
      result[i] = 'eh'; // Different sound when surrounded by 't'
    }
    
    // Handle other common blends
    if (result[i] === 'sil' && result[i-1] !== 'sil' && result[i+1] !== 'sil') {
      // Remove unnecessary brief silences between non-silence visemes
      // This makes speech look more natural
      result.splice(i, 1);
      i--; // Adjust index after splice
    }
  }
  
  return result;
}
  
  
  // Add improved approximation for unknown words
  approximateVisemes(word) {
    const visemes = [];
    const vowels = 'aeiou';
    let lastConsonant = null;
    
    for (let i = 0; i < word.length; i++) {
      const char = word[i];
      
      // Check for common digraphs first
      if (i < word.length - 1) {
        const digraph = word.substr(i, 2);
        if (digraph === 'th') {
          visemes.push('th');
          i++; // Skip next character
          continue;
        } else if (digraph === 'ch' || digraph === 'sh') {
          visemes.push('ch');
          i++; // Skip next character
          continue;
        } else if (digraph === 'ph') {
          visemes.push('f');
          i++; // Skip next character
          continue;
        }
      }
      
      // Handle vowels
      if (vowels.includes(char)) {
        // Map vowels more precisely
        const vowelViseme = 
          char === 'a' ? 'ah' : 
          char === 'e' ? 'eh' : 
          char === 'i' ? 'ih' : 
          char === 'o' ? 'oh' : 'uh';
        
        visemes.push(vowelViseme);
      } 
      // Handle consonants
      else {
        const consonantMap = {
          'b': 'p', 'p': 'p', 'm': 'p',
          'f': 'f', 'v': 'f',
          'w': 'w',
          'd': 't', 't': 't', 'n': 't',
          's': 's', 'z': 's',
          'r': 'r',
          'l': 'l',
          'j': 'ch',
          'k': 'k', 'g': 'k', 'c': 'k', 'q': 'k', 'x': 'k',
          'h': 'k', // Approximation
          'y': 'ih'
        };
        
        if (consonantMap[char]) {
          // Only add consonant if it's different from the last one
          // to avoid repetition that doesn't happen in real speech
          if (consonantMap[char] !== lastConsonant) {
            visemes.push(consonantMap[char]);
            lastConsonant = consonantMap[char];
          }
        }
      }
    }
    
    // If we couldn't determine any visemes, use a generic 'ah'
    if (visemes.length === 0) {
      visemes.push('ah');
    }
    
    return visemes;
  }
  

  setVisemeChangeCallback(callback) {
  this.onVisemeChange = callback;
}
  
}



// Export the VisemeGenerator class
export default VisemeGenerator;
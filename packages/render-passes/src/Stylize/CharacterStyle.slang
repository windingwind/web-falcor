/**
 * Per-material character style records (CharacterStyleBindings.ts), shared by the character passes.
 * One record per scene material, indexed by the material id of a hit or a draw; the host packs them in this layout.
 */

/** Values mirror the CharacterPart enum in CharacterStyleBindings.ts. */
static const uint kCharacterPartNone = 0;
static const uint kCharacterPartBody = 1;
static const uint kCharacterPartFace = 2;
static const uint kCharacterPartHair = 3;
static const uint kCharacterPartEye = 4;

/** Values mirror the HairStrandAxis enum in CharacterStyleBindings.ts. */
static const uint kHairStrandAxisTangent = 0;
static const uint kHairStrandAxisBitangent = 1;

/** Head index of a material without a head binding. Mirrors kNoHead in CharacterStyleBindings.ts. */
static const uint kNoHead = 0xffffffff;

/** 32 bytes; mirrors packRecords() in CharacterStyleBindings.ts. */
struct CharacterMaterialStyle
{
    uint part;            ///< kCharacterPart*.
    float outlineWidth;   ///< Multiplier of the outline base width; 0 = no outline.
    uint hairStrandAxis;  ///< kHairStrandAxis*.
    float hairShift;      ///< Strand highlight shift along the normal, [-1, 1].
    float3 outlineColor;  ///< Linear outline colour.
    uint head;            ///< Head binding index, or kNoHead.
};

/**
 * Record of `materialID`. Materials past the end of the table (a scene that gained materials after the bindings were
 * resolved) read as unbound, so a stale table never indexes out of bounds.
 */
CharacterMaterialStyle loadCharacterStyle(StructuredBuffer<CharacterMaterialStyle> styles, uint styleCount, uint materialID)
{
    if (materialID < styleCount) return styles[materialID];
    CharacterMaterialStyle unbound;
    unbound.part = kCharacterPartNone;
    unbound.outlineWidth = 1.f;
    unbound.hairStrandAxis = kHairStrandAxisTangent;
    unbound.hairShift = 0.f;
    unbound.outlineColor = float3(0.f);
    unbound.head = kNoHead;
    return unbound;
}
